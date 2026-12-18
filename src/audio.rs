//! Small cross-platform audio playback helper for OGG pronunciation files.
//!
//! On Windows the actual playback uses rodio/cpal. Other targets compile a
//! no-op so CI and headless builds do not require native audio libraries.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Sender};
use std::sync::OnceLock;

use anyhow::Result;

static PLAYER: OnceLock<Sender<PathBuf>> = OnceLock::new();

fn sender() -> &'static Sender<PathBuf> {
    PLAYER.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<PathBuf>();
        std::thread::Builder::new()
            .name("english-practice-audio".to_owned())
            .spawn(move || playback_loop(rx))
            .ok();
        tx
    })
}

/// Plays one OGG file, replacing any pronunciation already playing.
pub fn play_ogg(path: &Path) -> Result<()> {
    if path.is_file() {
        let _ = sender().send(path.to_path_buf());
    }
    Ok(())
}

#[cfg(windows)]
fn playback_loop(rx: std::sync::mpsc::Receiver<PathBuf>) {
    use std::fs::File;
    use std::io::BufReader;

    use rodio::{Decoder, OutputStream, Sink};

    let Ok((_stream, handle)) = OutputStream::try_default() else {
        return;
    };
    let mut sink: Option<Sink> = None;
    while let Ok(path) = rx.recv() {
        if let Some(previous) = sink.take() {
            previous.stop();
        }
        let Ok(file) = File::open(&path) else {
            continue;
        };
        let Ok(source) = Decoder::new(BufReader::new(file)) else {
            continue;
        };
        if let Ok(new_sink) = Sink::try_new(&handle) {
            new_sink.append(source);
            sink = Some(new_sink);
        }
    }
}

#[cfg(not(windows))]
fn playback_loop(_rx: std::sync::mpsc::Receiver<PathBuf>) {}
