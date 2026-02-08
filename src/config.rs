use std::path::{Path, PathBuf};

use serde::Deserialize;

#[derive(Debug, Clone)]
pub struct ModelPaths {
    pub gguf: PathBuf,
    pub config: PathBuf,
    pub tokenizer: PathBuf,
}

impl ModelPaths {
    pub fn new<P: AsRef<Path>>(gguf: P, config: P, tokenizer: P) -> Self {
        Self {
            gguf: gguf.as_ref().to_path_buf(),
            config: config.as_ref().to_path_buf(),
            tokenizer: tokenizer.as_ref().to_path_buf(),
        }
    }
}

impl Default for ModelPaths {
    fn default() -> Self {
        // Use assets downloaded during build
        let assets_dir = PathBuf::from(std::env!("MODEL_ASSETS_DIR"));
        Self {
            gguf: assets_dir.join("model.gguf"),
            config: assets_dir.join("config.json"),
            tokenizer: assets_dir.join("tokenizer.json"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct GenerationConfig {
    pub max_new_tokens: usize,
    pub min_new_tokens: usize,
    pub temperature: f64,
    pub top_p: f64,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 128,
            min_new_tokens: 8,
            temperature: 0.8,
            top_p: 0.95,
            repeat_penalty: 1.1,
            repeat_last_n: 64,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct HfConfig {
    pub attention_bias: bool,
    pub head_dim: usize,
    pub hidden_activation: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub num_key_value_heads: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub vocab_size: usize,
    pub final_logit_softcapping: Option<f64>,
    pub attn_logit_softcapping: Option<f64>,
    pub query_pre_attn_scalar: usize,
    pub sliding_window: usize,
    #[serde(rename = "_sliding_window_pattern")]
    pub sliding_window_pattern: usize,
    pub max_position_embeddings: usize,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub pad_token_id: Option<u32>,
}

impl From<HfConfig> for candle_transformers::models::gemma3::Config {
    fn from(cfg: HfConfig) -> Self {
        Self {
            attention_bias: cfg.attention_bias,
            head_dim: cfg.head_dim,
            hidden_activation: crate::chat::parse_activation(&cfg.hidden_activation),
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.intermediate_size,
            num_attention_heads: cfg.num_attention_heads,
            num_hidden_layers: cfg.num_hidden_layers,
            num_key_value_heads: cfg.num_key_value_heads,
            rms_norm_eps: cfg.rms_norm_eps,
            rope_theta: cfg.rope_theta,
            vocab_size: cfg.vocab_size,
            final_logit_softcapping: cfg.final_logit_softcapping,
            attn_logit_softcapping: cfg.attn_logit_softcapping,
            query_pre_attn_scalar: cfg.query_pre_attn_scalar,
            sliding_window: cfg.sliding_window,
            sliding_window_pattern: cfg.sliding_window_pattern,
            max_position_embeddings: cfg.max_position_embeddings,
            rope_local_base_freq: 10000.0,
        }
    }
}
