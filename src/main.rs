#![cfg_attr(target_arch = "wasm32", no_main)]

use bevy::prelude::*;
use bevy::render::settings::{InstanceFlags, RenderCreation, WgpuSettings, WgpuSettingsPriority};
use bevy::render::RenderPlugin;
use dreamy::prelude::*;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::wasm_bindgen;

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    run();
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(start)]
pub fn start() {
    run();
}

fn run() {
    #[cfg(target_arch = "wasm32")]
    console_error_panic_hook::set_once();

    let mut app = App::new();

    if cfg!(debug_assertions) {
        let mut wgpu_settings = WgpuSettings::default();
        // work around Vulkan validation errors on some Mesa drivers by
        // using WebGL2-level limits (disables GPU preprocessing) and
        // turning off validation layers
        // this is very annoying :>
        wgpu_settings.priority = WgpuSettingsPriority::WebGL2;
        wgpu_settings
            .instance_flags
            .remove(InstanceFlags::VALIDATION | InstanceFlags::GPU_BASED_VALIDATION);

        app.add_plugins(DefaultPlugins.set(RenderPlugin {
            render_creation: RenderCreation::Automatic(wgpu_settings),
            ..default()
        }));
    } else {
        app.add_plugins(DefaultPlugins);
    }

    app.add_plugins(DreamyPlugin::new())
        .add_systems(Startup, setup)
        .add_systems(Update, (sync_stream_to_ui, print_answer_stats, print_error))
        .run();
}

#[derive(Component)]
struct ResponseText;

#[derive(Resource)]
struct RequestEntity(Entity);

fn setup(mut commands: Commands) {
    commands.spawn(Camera2d);

    // UI root
    commands
        .spawn((
            Node {
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                flex_direction: FlexDirection::Column,
                padding: UiRect::all(Val::Px(20.0)),
                ..default()
            },
            BackgroundColor(Color::srgb(0.1, 0.1, 0.1)),
        ))
        .with_children(|parent| {
            // title
            parent.spawn((
                Text::new("Dreamy Library Example"),
                TextFont {
                    font_size: 32.0,
                    ..default()
                },
                TextColor(Color::srgb(0.9, 0.6, 0.2)),
            ));

            // zpacing.
            parent.spawn(Node {
                height: Val::Px(20.0),
                ..default()
            });

            // prompt
            parent.spawn((
                Text::new("Prompt: Explain Rust in one sentence."),
                TextFont {
                    font_size: 20.0,
                    ..default()
                },
                TextColor(Color::srgb(0.8, 0.8, 0.8)),
            ));

            // spacing
            parent.spawn(Node {
                height: Val::Px(20.0),
                ..default()
            });

            // response (streaming)
            parent.spawn((
                Text::new("Response: "),
                TextFont {
                    font_size: 18.0,
                    ..default()
                },
                TextColor(Color::srgb(0.2, 0.9, 0.4)),
                ResponseText,
            ));

            // instructions
            parent.spawn(Node {
                height: Val::Px(40.0),
                ..default()
            });

            parent.spawn((
                Text::new("Press Esc to exit"),
                TextFont {
                    font_size: 14.0,
                    ..default()
                },
                TextColor(Color::srgb(0.5, 0.5, 0.5)),
            ));
        });

    let request_entity = commands
        .spawn(DreamyRequest::new("Explain Rust in one sentence."))
        .id();
    commands.insert_resource(RequestEntity(request_entity));
}

fn sync_stream_to_ui(
    request: Res<RequestEntity>,
    streams: Query<&DreamyStream>,
    mut query: Query<&mut Text, With<ResponseText>>,
) {
    let Ok(stream) = streams.get(request.0) else {
        return;
    };
    let Ok(mut text) = query.single_mut() else {
        return;
    };
    text.0 = format!("Response: {}", stream.0);
}

fn print_answer_stats(
    answers: Query<&DreamyAnswer, Added<DreamyAnswer>>,
) {
    for ev in answers.iter() {
        println!("\n\nResponse complete.");
        println!("  Generated tokens: {}", ev.answer.generated_tokens);
        println!("  Duration: {:.2}s", ev.answer.duration.as_secs_f64());
        println!("  Throughput: {:.1} tokens/s", ev.answer.tokens_per_second);
    }
}

fn print_error(
    errors: Query<&DreamyError, Added<DreamyError>>,
) {
    for ev in errors.iter() {
        eprintln!("\nError: {}", ev.error);
    }
}
