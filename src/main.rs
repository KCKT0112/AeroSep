use aerosep::{npy, wav, SeparationOptions, Separator};
use anyhow::{bail, Context, Result};
use clap::Parser;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(
    name = "aerosep-infer",
    version,
    about = "AeroSep: Zero-DLL Pure-Rust 48kHz Dual-Mode Harmonic-Noise Vocal Separator"
)]
struct Args {
    /// Path to packed `.aspm` model file (auto-discovers `models/aerosep_48k_q8.aspm` or `fp16` if omitted)
    #[arg(short, long)]
    model: Option<PathBuf>,

    /// Input `.wav` file or directory of `.wav` files (auto-resampled to 48,000 Hz if needed)
    #[arg(short, long)]
    input: PathBuf,

    /// Output harmonic `.wav` (or `.npy`) path, or output directory in batch mode
    #[arg(long)]
    out_harm: Option<PathBuf>,

    /// Optional output breath/noise `.wav` (or `.npy`) path (`x_noise = x_mix - x_harm`)
    #[arg(long)]
    out_noise: Option<PathBuf>,

    /// Output directory when `--out-harm` is omitted (writes `<stem>_harm.wav` and `<stem>_noise.wav`)
    #[arg(short, long)]
    output_dir: Option<PathBuf>,

    /// Optional F0 contour `.npy` file (or directory of `<stem>.npy` in batch mode); omit for blind mode
    #[arg(long)]
    f0: Option<PathBuf>,

    /// Hop size (in 48kHz samples) of `--f0` (`240` = 200 Hz, `480` = 100 Hz)
    #[arg(long, default_value_t = 240)]
    f0_hop: usize,

    /// Write 32-bit IEEE float WAV (default: true for exact `harm + noise == mix` conservation; pass `--pcm16` for 16-bit PCM)
    #[arg(long, default_value_t = false)]
    pcm16: bool,

    /// Streaming chunk duration in seconds (default: 4.0s for L3-cache locality)
    #[arg(long, default_value_t = 4.0)]
    chunk_sec: f64,
}

fn resolve_default_model() -> Result<PathBuf> {
    let candidates = [
        "models/aerosep_48k_q8.aspm",
        "models/aerosep_48k_fp16.aspm",
        "aerosep_48k_q8.aspm",
        "aerosep_48k_fp16.aspm",
    ];
    for c in candidates {
        let p = PathBuf::from(c);
        if p.is_file() {
            return Ok(p);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for c in candidates {
                let p = dir.join(c);
                if p.is_file() {
                    return Ok(p);
                }
            }
        }
    }
    bail!("No `--model` specified and no default `.aspm` model found under `./models/`")
}

fn write_track(path: &Path, samples: &[f32], sr: u32, pcm16: bool) -> Result<()> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("wav")
        .to_ascii_lowercase();
    if ext == "npy" {
        npy::write_npy_1d_f32(path, samples)
    } else if pcm16 {
        wav::write_wav_pcm16(path, samples, sr)
    } else {
        wav::write_wav_f32(path, samples, sr)
    }
}

fn process_one(
    sep: &Separator,
    in_wav: &Path,
    out_harm: Option<&Path>,
    out_noise: Option<&Path>,
    f0_path: Option<&Path>,
    opts: &SeparationOptions,
    pcm16: bool,
) -> Result<(f64, f64)> {
    let (wav_48k, orig_sr) = wav::read_wav_48k_mono(in_wav)?;
    let f0_data = match f0_path {
        Some(p) if p.is_file() => Some(npy::read_npy_1d_f32(p)?),
        _ => None,
    };

    let t0 = Instant::now();
    let res = sep.separate(&wav_48k, f0_data.as_deref(), opts)?;
    let elapsed = t0.elapsed().as_secs_f64();
    let dur = (wav_48k.len() as f64) / (res.sample_rate as f64);

    if let Some(hp) = out_harm {
        write_track(hp, &res.harmonic, res.sample_rate, pcm16)?;
    }
    if let Some(np) = out_noise {
        write_track(np, &res.noise, res.sample_rate, pcm16)?;
    }

    let mode_tag = if f0_data.is_some() { "F0-guided" } else { "blind" };
    println!(
        "[aerosep] {} ({} Hz -> 48kHz, {:.2}s, {}) => {:.1} ms ({:.1}x real-time)",
        in_wav.file_name().and_then(|s| s.to_str()).unwrap_or("audio"),
        orig_sr,
        dur,
        mode_tag,
        elapsed * 1000.0,
        dur / elapsed.max(1.0e-9)
    );
    Ok((dur, elapsed))
}

fn main() -> Result<()> {
    let args = Args::parse();
    let model_path = match args.model {
        Some(p) => p,
        None => resolve_default_model()?,
    };

    let t_load = Instant::now();
    let sep = Separator::load(&model_path)?;
    println!(
        "[aerosep] Loaded `{}` (quant={}, load={:.1} ms)",
        model_path.display(),
        sep.quant,
        t_load.elapsed().as_secs_f64() * 1000.0
    );

    let opts = SeparationOptions {
        f0_hop_size: args.f0_hop,
        chunk_samples: ((args.chunk_sec.max(1.5)) * 48_000.0).round() as usize,
        overlap_samples: 12_000,
    };

    if args.input.is_file() {
        let stem = args
            .input
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("output");
        let base_dir = args
            .output_dir
            .clone()
            .unwrap_or_else(|| args.input.parent().unwrap_or(Path::new(".")).to_path_buf());
        let harm_p = args
            .out_harm
            .clone()
            .unwrap_or_else(|| base_dir.join(format!("{}_harm.wav", stem)));
        let noise_p = if args.out_harm.is_some() && args.out_noise.is_none() {
            None
        } else {
            Some(
                args.out_noise
                    .clone()
                    .unwrap_or_else(|| base_dir.join(format!("{}_noise.wav", stem))),
            )
        };
        process_one(
            &sep,
            &args.input,
            Some(&harm_p),
            noise_p.as_deref(),
            args.f0.as_deref(),
            &opts,
            args.pcm16,
        )?;
    } else if args.input.is_dir() {
        let out_dir = args
            .output_dir
            .or(args.out_harm)
            .unwrap_or_else(|| args.input.join("separated"));
        fs::create_dir_all(&out_dir)?;

        let mut wavs: Vec<PathBuf> = fs::read_dir(&args.input)
            .with_context(|| format!("failed to list {}", args.input.display()))?
            .filter_map(|e| e.ok().map(|v| v.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|s| s.to_str())
                        .map_or(false, |ext| ext.eq_ignore_ascii_case("wav"))
            })
            .collect();
        wavs.sort();
        if wavs.is_empty() {
            bail!("No .wav files found in {}", args.input.display());
        }

        let mut tot_dur = 0.0f64;
        let mut tot_sec = 0.0f64;
        for wp in &wavs {
            let stem = wp.file_stem().and_then(|s| s.to_str()).unwrap_or("utt");
            let hp = out_dir.join(format!("{}_harm.wav", stem));
            let np = out_dir.join(format!("{}_noise.wav", stem));
            let fp = args.f0.as_ref().map(|d| d.join(format!("{}.npy", stem)));
            let (d, s) = process_one(&sep, wp, Some(&hp), Some(&np), fp.as_deref(), &opts, args.pcm16)?;
            tot_dur += d;
            tot_sec += s;
        }
        println!(
            "[aerosep] Batch finished: {} files ({:.1}s audio) in {:.2}s ({:.1}x real-time)",
            wavs.len(),
            tot_dur,
            tot_sec,
            tot_dur / tot_sec.max(1.0e-9)
        );
    } else {
        bail!("Input path does not exist: {}", args.input.display());
    }

    Ok(())
}
