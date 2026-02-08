pub mod answer;
pub mod bevy;
pub mod chat;
pub mod config;
pub mod engine;
pub mod gguf;
pub mod quantized_gemma3;

pub mod prelude {
    pub use crate::answer::Answer;
    pub use crate::bevy::{
        ask_once, stdout, AnswerEvent, AskEvent, DreamyAnswer, DreamyError, DreamyModelSource,
        DreamyPlugin, DreamyQuickstartPlugin, DreamyRequest, DreamySet, DreamyStream, ErrorEvent,
        TokenEvent,
    };
    pub use crate::config::{GenerationConfig, ModelPaths};
    pub use crate::engine::{Ask, DreamyEngine};
}

pub use bevy::DreamyPlugin;
