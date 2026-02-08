use bevy::app::ScheduleRunnerPlugin;
use bevy::prelude::*;
use std::time::Duration;

use dreamy::bevy::DreamyQuickstartPlugin;

fn main() {
    App::new()
        .add_plugins(MinimalPlugins)
        .add_plugins(DreamyQuickstartPlugin::new("Explain Rust in one sentence."))
        .run();
}
