use std::io::{Read, Seek};
use std::path::Path;

use anyhow::Result;

pub fn read_token_ids<P: AsRef<Path>>(path: P) -> Result<(Option<u32>, Option<u32>)> {
    let mut file = std::fs::File::open(path)?;
    read_token_ids_from_reader(&mut file)
}

pub fn read_token_ids_from_bytes(bytes: &[u8]) -> Result<(Option<u32>, Option<u32>)> {
    let mut cursor = std::io::Cursor::new(bytes);
    read_token_ids_from_reader(&mut cursor)
}

fn read_token_ids_from_reader<R: Read + Seek>(reader: &mut R) -> Result<(Option<u32>, Option<u32>)> {
    let content = candle_core::quantized::gguf_file::Content::read(reader)?;
    let bos = content
        .metadata
        .get("tokenizer.ggml.bos_token_id")
        .and_then(|v| match v {
            candle_core::quantized::gguf_file::Value::U32(x) => Some(*x),
            candle_core::quantized::gguf_file::Value::U64(x) => Some(*x as u32),
            _ => None,
        });
    let eos = content
        .metadata
        .get("tokenizer.ggml.eos_token_id")
        .and_then(|v| match v {
            candle_core::quantized::gguf_file::Value::U32(x) => Some(*x),
            candle_core::quantized::gguf_file::Value::U64(x) => Some(*x as u32),
            _ => None,
        });
    Ok((bos, eos))
}
