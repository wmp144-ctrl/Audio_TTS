// File transcription CLI for the TinyASR engine (used by Persian-Lombalo).
//
// usage: tinyasr_cli <model.tzf> <silero_vad.onnx> <audio.wav> [beam] [threads] [lang]
//
// audio.wav must be 16 kHz mono PCM (the application converts input audio first).
// Based on the TinyASR Rust API as used by the official engine examples
// (Models::load + Transcription::new).

use std::env;
use std::fs;

fn read_wav(path: &str) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path).unwrap_or_else(|e| {
        eprintln!("cannot open wav {path}: {e}");
        std::process::exit(2);
    });
    let spec = reader.spec();
    if spec.sample_rate != 16000 {
        eprintln!("wav must be 16 kHz, got {}", spec.sample_rate);
        std::process::exit(2);
    }
    let channels = spec.channels as usize;
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().map(|s| s.unwrap_or(0.0)).collect(),
        hound::SampleFormat::Int => {
            let scale = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader.samples::<i32>().map(|s| s.unwrap_or(0) as f32 / scale).collect()
        }
    };
    if channels <= 1 {
        samples
    } else {
        samples
            .chunks(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect()
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: tinyasr_cli <model.tzf> <silero_vad.onnx> <audio.wav> [beam] [threads] [lang]");
        std::process::exit(2);
    }
    let model_path = &args[1];
    let vad_path = &args[2];
    let wav_path = &args[3];
    let beam: usize = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(4);
    let threads: usize = args.get(5).and_then(|v| v.parse().ok()).unwrap_or(2);
    let lang = args.get(6).cloned().unwrap_or_else(|| "fa".to_string());

    let asr = fs::read(model_path).unwrap_or_else(|e| {
        eprintln!("cannot read model {model_path}: {e}");
        std::process::exit(2);
    });
    let vad = fs::read(vad_path).unwrap_or_else(|e| {
        eprintln!("cannot read vad {vad_path}: {e}");
        std::process::exit(2);
    });
    let audio = read_wav(wav_path);

    let mut models = tinyasr::Models::load(tinyasr::Files { asr: &asr, vad: &vad }).unwrap_or_else(|e| {
        eprintln!("cannot load tinyasr models: {e:?}");
        std::process::exit(3);
    });
    models.set_threads(threads.max(1));

    let mut text = String::new();
    for words in tinyasr::Transcription::new(&models, &audio, &[lang.as_str()], beam) {
        for w in words {
            if !text.is_empty() && !w.join {
                text.push(' ');
            }
            text.push_str(&w.text);
        }
    }
    println!("{}", text.trim());
}
