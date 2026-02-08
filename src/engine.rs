use std::io::Write;
use std::time::Instant;

use anyhow::Result;
use candle_core::{Device, IndexOp, Tensor};
use tokenizers::Tokenizer;

use crate::answer::Answer;
use crate::chat::{format_single_turn, truncate_at_end_of_turn};
use crate::config::{GenerationConfig, HfConfig, ModelPaths};
use crate::gguf::{read_token_ids, read_token_ids_from_bytes};
use crate::quantized_gemma3;

pub struct DreamyEngine {
    model: quantized_gemma3::Model,
    tokenizer: Tokenizer,
    device: Device,
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
    gen: GenerationConfig,
}

impl DreamyEngine {
    /// loads the model from files on disk
    pub fn load(paths: ModelPaths) -> Result<Self> {
        let device = Device::Cpu;
        let hf_config: HfConfig = serde_json::from_str(&std::fs::read_to_string(&paths.config)?)?;
        let _pad_token_id = hf_config.pad_token_id;
        let (gguf_bos, gguf_eos) = read_token_ids(&paths.gguf).unwrap_or((None, None));
        let eos_token_id = gguf_eos.or(hf_config.eos_token_id);
        let bos_token_id = gguf_bos.or(hf_config.bos_token_id);
        let config: candle_transformers::models::gemma3::Config = hf_config.into();
        let tokenizer = Tokenizer::from_file(&paths.tokenizer)
            .map_err(|e| anyhow::anyhow!("Tokenizer error: {:?}", e))?;
        let vb = candle_transformers::quantized_var_builder::VarBuilder::from_gguf(
            &paths.gguf,
            &device,
        )?;
        let model = quantized_gemma3::Model::new(&config, vb)?;
        Ok(Self {
            model,
            tokenizer,
            device,
            bos_token_id,
            eos_token_id,
            gen: GenerationConfig::default(),
        })
    }

    /// loads the model from in-memory bytes (embedded assets)
    pub fn load_from_memory(
        gguf_bytes: &[u8],
        config_json: &str,
        tokenizer_json: &str,
    ) -> Result<Self> {
        let device = Device::Cpu;

        // parse the config
        let hf_config: HfConfig = serde_json::from_str(config_json)?;
        let _pad_token_id = hf_config.pad_token_id;

        // read token IDs from the GGUF bytes
        let (gguf_bos, gguf_eos) = read_token_ids_from_bytes(gguf_bytes).unwrap_or((None, None));
        let eos_token_id = gguf_eos.or(hf_config.eos_token_id);
        let bos_token_id = gguf_bos.or(hf_config.bos_token_id);

        let config: candle_transformers::models::gemma3::Config = hf_config.into();

        // load the tokenizer from a JSON string.
        let tokenizer = Tokenizer::from_bytes(tokenizer_json)
            .map_err(|e| anyhow::anyhow!("Tokenizer error: {:?}", e))?;

        // load the GGUF model from bytes.
        let vb = candle_transformers::quantized_var_builder::VarBuilder::from_gguf_buffer(
            gguf_bytes,
            &device,
        )?;

        let model = quantized_gemma3::Model::new(&config, vb)?;

        Ok(Self {
            model,
            tokenizer,
            device,
            bos_token_id,
            eos_token_id,
            gen: GenerationConfig::default(),
        })
    }

    pub fn generation_config(&self) -> &GenerationConfig {
        &self.gen
    }

    pub fn set_generation_config(&mut self, gen: GenerationConfig) {
        self.gen = gen;
    }

    pub fn ask<'a>(&'a mut self, prompt: impl Into<String>) -> Ask<'a> {
        let gen = self.gen.clone();
        Ask {
            engine: self,
            prompt: prompt.into(),
            gen,
            format_chat: true,
        }
    }
}

pub struct Ask<'a> {
    engine: &'a mut DreamyEngine,
    prompt: String,
    gen: GenerationConfig,
    format_chat: bool,
}

impl<'a> Ask<'a> {
    pub fn raw(mut self) -> Self {
        self.format_chat = false;
        self
    }

    pub fn temperature(mut self, value: f64) -> Self {
        self.gen.temperature = value;
        self
    }

    pub fn top_p(mut self, value: f64) -> Self {
        self.gen.top_p = value;
        self
    }

    pub fn max_tokens(mut self, value: usize) -> Self {
        self.gen.max_new_tokens = value;
        self
    }

    pub fn min_tokens(mut self, value: usize) -> Self {
        self.gen.min_new_tokens = value;
        self
    }

    pub fn repeat_penalty(mut self, value: f32) -> Self {
        self.gen.repeat_penalty = value;
        self
    }

    pub fn repeat_last_n(mut self, value: usize) -> Self {
        self.gen.repeat_last_n = value;
        self
    }

    pub fn run(self) -> Result<Answer> {
        self.stream_with(|_chunk| Ok(()))
    }

    pub fn stream<W: Write>(self, out: &mut W) -> Result<Answer> {
        self.stream_with(|chunk| {
            out.write_all(chunk.as_bytes())?;
            out.flush()?;
            Ok(())
        })
    }

    pub fn stream_with<F>(self, mut on_chunk: F) -> Result<Answer>
    where
        F: FnMut(&str) -> Result<()>,
    {
        let prompt = if self.format_chat {
            format_single_turn(&self.prompt)
        } else {
            self.prompt
        };
        generate(self.engine, &prompt, &self.gen, &mut on_chunk)
    }
}

fn generate<F>(
    engine: &mut DreamyEngine,
    prompt: &str,
    gen: &GenerationConfig,
    on_chunk: &mut F,
) -> Result<Answer>
where
    F: FnMut(&str) -> Result<()>,
{
    let encoding = engine
        .tokenizer
        .encode(prompt, true)
        .map_err(|e| anyhow::anyhow!("Tokenization error: {:?}", e))?;
    let mut tokens: Vec<u32> = encoding.get_ids().to_vec();
    if let Some(eos) = engine.eos_token_id {
        if tokens.last().copied() == Some(eos) {
            tokens.pop();
        }
    }
    if let Some(bos) = engine.bos_token_id {
        if tokens.first().copied() != Some(bos) {
            tokens.insert(0, bos);
        }
    }

    let mut generated: Vec<u32> = Vec::with_capacity(gen.max_new_tokens);
    let mut processor = candle_transformers::generation::LogitsProcessor::new(
        42,
        Some(gen.temperature),
        Some(gen.top_p),
    );

    engine.model.clear_kv_cache();
    let mut logits = {
        let input_tensor = Tensor::new(tokens.clone(), &engine.device)?.unsqueeze(0)?;
        engine.model.forward(&input_tensor, 0)?
    };

    let start = Instant::now();
    let mut generated_text = String::new();
    for _step in 0..gen.max_new_tokens {
        let mut last_logits = logits.i((0, 0))?;
        if gen.repeat_penalty != 1.0 && !tokens.is_empty() {
            let start_at = tokens.len().saturating_sub(gen.repeat_last_n);
            last_logits = candle_transformers::utils::apply_repeat_penalty(
                &last_logits,
                gen.repeat_penalty,
                &tokens[start_at..],
            )?;
        }
        let token = processor.sample(&last_logits)?;
        if Some(token) == engine.eos_token_id {
            break;
        }
        tokens.push(token);
        generated.push(token);
        if let Ok(piece) = engine.tokenizer.decode(&[token], true) {
            if piece.contains(crate::chat::END_OF_TURN) {
                break;
            }
            generated_text.push_str(&piece);
            on_chunk(&piece)?;
            if truncate_at_end_of_turn(&mut generated_text) {
                break;
            }
        }

        let input_tensor = Tensor::new(vec![token], &engine.device)?.unsqueeze(0)?;
        let seqlen_offset = tokens.len() - 1;
        logits = engine.model.forward(&input_tensor, seqlen_offset)?;
    }

    let duration = start.elapsed();
    let tps = if duration.as_secs_f64() > 0.0 {
        generated.len() as f64 / duration.as_secs_f64()
    } else {
        0.0
    };

    let generated_tokens = generated.len();
    Ok(Answer {
        text: generated_text.trim().to_string(),
        tokens: generated,
        generated_tokens,
        duration,
        tokens_per_second: tps,
    })
}
