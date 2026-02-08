use std::collections::HashMap;
use std::sync::{mpsc, Mutex};

use bevy::prelude::*;

use crate::answer::Answer;
use crate::config::ModelPaths;
use crate::engine::DreamyEngine;

/// system sets used by the Dreamy Bevy integration
#[derive(SystemSet, Debug, Hash, PartialEq, Eq, Clone)]
pub enum DreamySet {
    Enqueue,
    Run,
    Collect,
}

/// model loading source for the Dreamy Bevy plugin
#[derive(Resource, Clone)]
pub enum DreamyModelSource {
    Embedded,
    Files(ModelPaths),
    Memory {
        gguf: &'static [u8],
        config: &'static str,
        tokenizer: &'static str,
    },
}

impl Default for DreamyModelSource {
    fn default() -> Self {
        Self::Embedded
    }
}

/// main Dreamy plugin for embedding the model in a Bevy app
pub struct DreamyPlugin {
    source: DreamyModelSource,
}

impl DreamyPlugin {
    pub fn new() -> Self {
        Self {
            source: DreamyModelSource::Embedded,
        }
    }

    pub fn embedded() -> Self {
        Self::new()
    }

    pub fn from_paths(paths: ModelPaths) -> Self {
        Self {
            source: DreamyModelSource::Files(paths),
        }
    }

    pub fn from_memory(
        gguf: &'static [u8],
        config: &'static str,
        tokenizer: &'static str,
    ) -> Self {
        Self {
            source: DreamyModelSource::Memory {
                gguf,
                config,
                tokenizer,
            },
        }
    }

    pub fn quickstart(prompt: impl Into<String>) -> DreamyQuickstartPlugin {
        DreamyQuickstartPlugin::new(prompt)
    }
}

impl Plugin for DreamyPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(self.source.clone())
            .init_resource::<ModelLoadingState>()
            .init_resource::<DreamyIdCounter>()
            .init_resource::<DreamyRequestMap>()
            .add_message::<AskEvent>()
            .add_message::<TokenEvent>()
            .add_message::<AnswerEvent>()
            .add_message::<ErrorEvent>()
            .add_systems(Startup, init_model)
            .add_systems(Update, enqueue_component_requests.in_set(DreamySet::Enqueue))
            .add_systems(Update, handle_ask_events.in_set(DreamySet::Run).after(DreamySet::Enqueue))
            .add_systems(
                Update,
                drain_worker_events
                    .in_set(DreamySet::Collect)
                    .after(DreamySet::Run),
            )
            .add_systems(
                Update,
                (
                    apply_token_events_to_components,
                    apply_answer_events_to_components,
                    apply_error_events_to_components,
                )
                    .in_set(DreamySet::Collect)
                    .after(drain_worker_events),
            );
    }
}

/// quickstart plugin that sends one prompt and prints output to stdout
pub struct DreamyQuickstartPlugin {
    prompt: String,
}

impl DreamyQuickstartPlugin {
    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
        }
    }
}

impl Plugin for DreamyQuickstartPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(DreamyPlugin::new())
            .add_systems(Update, (ask_once(self.prompt.clone()), stdout));
    }
}

#[derive(Resource)]
struct DreamyWorker {
    tx: mpsc::Sender<WorkerRequest>,
    rx: Mutex<mpsc::Receiver<WorkerEvent>>,
}

enum WorkerRequest {
    Ask { id: u64, prompt: String, stream: bool },
}

enum WorkerEvent {
    Token { id: u64, chunk: String },
    Answer { id: u64, answer: Answer },
    Error { id: u64, error: String },
}

/// event used to request a response
#[derive(Message, Debug, Clone)]
pub struct AskEvent {
    pub id: u64,
    pub prompt: String,
    pub stream: bool,
}

/// event emitted for each generated chunk when streaming
#[derive(Message, Debug, Clone)]
pub struct TokenEvent {
    pub id: u64,
    pub chunk: String,
}

/// event emitted when the response is complete
#[derive(Message, Debug, Clone)]
pub struct AnswerEvent {
    pub id: u64,
    pub answer: Answer,
}

/// event emitted on error
#[derive(Message, Debug, Clone)]
pub struct ErrorEvent {
    pub id: u64,
    pub error: String,
}

/// component request that can be spawned on any entity.
#[derive(Component, Debug, Clone)]
pub struct DreamyRequest {
    pub prompt: String,
    pub stream: bool,
    pub id: Option<u64>,
}

impl DreamyRequest {
    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            stream: true,
            id: None,
        }
    }

    pub fn non_streaming(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            stream: false,
            id: None,
        }
    }

    pub fn with_streaming(mut self, stream: bool) -> Self {
        self.stream = stream;
        self
    }

    pub fn with_id(mut self, id: u64) -> Self {
        self.id = Some(id);
        self
    }
}

/// Streaming text accumulated from token events.
#[derive(Component, Debug, Clone, Default)]
pub struct DreamyStream(pub String);

/// Completed response attached to the request entity.
#[derive(Component, Debug, Clone)]
pub struct DreamyAnswer {
    pub answer: Answer,
}

/// Error attached to the request entity.
#[derive(Component, Debug, Clone)]
pub struct DreamyError {
    pub error: String,
}

/// Engine load state.
#[derive(Resource, Default)]
pub enum ModelLoadingState {
    #[default]
    Loading,
    Loaded,
    Error(String),
}

#[derive(Resource, Default)]
struct DreamyIdCounter(u64);

#[derive(Resource, Default)]
struct DreamyRequestMap(HashMap<u64, Entity>);

fn init_model(
    mut commands: Commands,
    mut state: ResMut<ModelLoadingState>,
    source: Res<DreamyModelSource>,
) {
    info!("initializing Dreamy engine...");

    let result = match &*source {
        DreamyModelSource::Embedded => DreamyEngine::load_from_memory(
            include_bytes!("assets/model.gguf"),
            include_str!("assets/config.json"),
            include_str!("assets/tokenizer.json"),
        ),
        DreamyModelSource::Files(paths) => DreamyEngine::load(paths.clone()),
        DreamyModelSource::Memory {
            gguf,
            config,
            tokenizer,
        } => DreamyEngine::load_from_memory(gguf, config, tokenizer),
    };

    match result {
        Ok(engine) => match spawn_worker(engine) {
            Ok(worker) => {
                commands.insert_resource(worker);
                *state = ModelLoadingState::Loaded;
                info!("dreamy engine ready. model loaded successfully.");
            }
            Err(e) => {
                let err_msg = format!("failed to start worker thread: {}", e);
                error!("{}", err_msg);
                *state = ModelLoadingState::Error(err_msg);
            }
        },
        Err(e) => {
            let err_msg = format!("{}", e);
            error!("failed to load model: {}", err_msg);
            *state = ModelLoadingState::Error(err_msg);
        }
    }
}

fn spawn_worker(engine: DreamyEngine) -> std::io::Result<DreamyWorker> {
    let (req_tx, req_rx) = mpsc::channel::<WorkerRequest>();
    let (ev_tx, ev_rx) = mpsc::channel::<WorkerEvent>();

    std::thread::Builder::new()
        .name("dreamy-worker".to_string())
        .spawn(move || worker_loop(engine, req_rx, ev_tx))?;

    Ok(DreamyWorker {
        tx: req_tx,
        rx: Mutex::new(ev_rx),
    })
}

fn worker_loop(
    mut engine: DreamyEngine,
    req_rx: mpsc::Receiver<WorkerRequest>,
    ev_tx: mpsc::Sender<WorkerEvent>,
) {
    for req in req_rx {
        match req {
            WorkerRequest::Ask { id, prompt, stream } => {
                let ask = engine.ask(prompt);
                let result = if stream {
                    let ev_tx = ev_tx.clone();
                    ask.stream_with(|chunk| {
                        let _ = ev_tx.send(WorkerEvent::Token {
                            id,
                            chunk: chunk.to_string(),
                        });
                        Ok(())
                    })
                } else {
                    ask.run()
                };

                match result {
                    Ok(answer) => {
                        let _ = ev_tx.send(WorkerEvent::Answer { id, answer });
                    }
                    Err(e) => {
                        let _ = ev_tx.send(WorkerEvent::Error {
                            id,
                            error: format!("{}", e),
                        });
                    }
                }
            }
        }
    }
}

fn handle_ask_events(
    worker: Option<Res<DreamyWorker>>,
    mut asks: MessageReader<AskEvent>,
    mut errors: MessageWriter<ErrorEvent>,
) {
    let Some(worker) = worker else {
        for ev in asks.read() {
            errors.write(ErrorEvent {
                id: ev.id,
                error: "model is not loaded yet".to_string(),
            });
        }
        return;
    };

    for ev in asks.read() {
        if worker
            .tx
            .send(WorkerRequest::Ask {
                id: ev.id,
                prompt: ev.prompt.clone(),
                stream: ev.stream,
            })
            .is_err()
        {
            errors.write(ErrorEvent {
                id: ev.id,
                error: "worker thread is not available".to_string(),
            });
        }
    }
}

fn drain_worker_events(
    worker: Option<Res<DreamyWorker>>,
    mut tokens: MessageWriter<TokenEvent>,
    mut answers: MessageWriter<AnswerEvent>,
    mut errors: MessageWriter<ErrorEvent>,
) {
    let Some(worker) = worker else {
        return;
    };

    let Ok(rx) = worker.rx.lock() else {
        return;
    };

    while let Ok(ev) = rx.try_recv() {
        match ev {
            WorkerEvent::Token { id, chunk } => {
                tokens.write(TokenEvent { id, chunk });
            }
            WorkerEvent::Answer { id, answer } => {
                answers.write(AnswerEvent { id, answer });
            }
            WorkerEvent::Error { id, error } => {
                errors.write(ErrorEvent { id, error });
            }
        }
    }
}

fn enqueue_component_requests(
    mut counter: ResMut<DreamyIdCounter>,
    mut map: ResMut<DreamyRequestMap>,
    mut asks: MessageWriter<AskEvent>,
    mut requests: Query<(Entity, &mut DreamyRequest), Added<DreamyRequest>>,
) {
    for (entity, mut request) in requests.iter_mut() {
        let id = request.id.unwrap_or_else(|| {
            counter.0 += 1;
            counter.0
        });
        request.id = Some(id);
        if map.0.insert(id, entity).is_some() {
            warn!("dreamy request id {} was already in use, mapping replaced", id);
        }
        asks.write(AskEvent {
            id,
            prompt: request.prompt.clone(),
            stream: request.stream,
        });
    }
}

fn apply_token_events_to_components(
    mut commands: Commands,
    map: Res<DreamyRequestMap>,
    mut tokens: MessageReader<TokenEvent>,
    mut streams: Query<&mut DreamyStream>,
) {
    for ev in tokens.read() {
        let Some(&entity) = map.0.get(&ev.id) else {
            continue;
        };

        if let Ok(mut stream) = streams.get_mut(entity) {
            stream.0.push_str(&ev.chunk);
        } else {
            commands
                .entity(entity)
                .insert(DreamyStream(ev.chunk.clone()));
        }
    }
}

fn apply_answer_events_to_components(
    mut commands: Commands,
    mut answers: MessageReader<AnswerEvent>,
    mut map: ResMut<DreamyRequestMap>,
    mut streams: Query<&mut DreamyStream>,
) {
    for ev in answers.read() {
        let Some(entity) = map.0.remove(&ev.id) else {
            continue;
        };

        commands.entity(entity).insert(DreamyAnswer {
            answer: ev.answer.clone(),
        });

        if let Ok(mut stream) = streams.get_mut(entity) {
            stream.0 = ev.answer.text.clone();
        } else {
            commands
                .entity(entity)
                .insert(DreamyStream(ev.answer.text.clone()));
        }
    }
}

fn apply_error_events_to_components(
    mut commands: Commands,
    mut errors: MessageReader<ErrorEvent>,
    mut map: ResMut<DreamyRequestMap>,
) {
    for ev in errors.read() {
        let Some(entity) = map.0.remove(&ev.id) else {
            continue;
        };

        commands.entity(entity).insert(DreamyError {
            error: ev.error.clone(),
        });
    }
}

/// sends a single prompt once using the message API.
pub fn ask_once(
    prompt: impl Into<String>,
) -> impl FnMut(Local<bool>, MessageWriter<AskEvent>) + 'static {
    let prompt = prompt.into();
    move |mut once: Local<bool>, mut writer: MessageWriter<AskEvent>| {
        if *once {
            return;
        }
        *once = true;
        writer.write(AskEvent {
            id: 1,
            prompt: prompt.clone(),
            stream: true,
        });
    }
}

pub fn stdout(
    mut tokens: MessageReader<TokenEvent>,
    mut answers: MessageReader<AnswerEvent>,
    mut errors: MessageReader<ErrorEvent>,
) {
    use std::io::Write;

    for ev in tokens.read() {
        print!("{}", ev.chunk);
        std::io::stdout().flush().ok();
    }

    for ev in answers.read() {
        println!("\n\nResponse complete.");
        println!("  Generated tokens: {}", ev.answer.generated_tokens);
        println!("  Duration: {:.2}s", ev.answer.duration.as_secs_f64());
        println!("  Throughput: {:.1} tokens/s", ev.answer.tokens_per_second);
    }

    for ev in errors.read() {
        eprintln!("\nError: {}", ev.error);
    }
}
