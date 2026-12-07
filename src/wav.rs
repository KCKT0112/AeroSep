use anyhow::{bail, Context, Result};
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use std::path::Path;

/// Read a WAV file (mono or multi-channel, PCM 8/16/24/32 or Float32) into mono `f32` + sample rate.
pub fn read_wav_mono_f32(path: &Path) -> Result<(Vec<f32>, u32)> {
    let mut reader = WavReader::open(path)
        .with_context(|| format!("failed to open WAV {}", path.display()))?;
    let spec = reader.spec();
    let ch = (spec.channels as usize).max(1);
    let sr = spec.sample_rate;

    let raw_mono: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (SampleFormat::Float, 32) => {
            let samples: Vec<f32> = reader.samples::<f32>().collect::<std::result::Result<_, _>>()?;
            downmix_channels(&samples, ch)
        }
        (SampleFormat::Int, bits) if bits <= 32 => {
            let scale = 1.0f64 / ((1i64 << (bits - 1)) as f64);
            let samples: Vec<f32> = reader
                .samples::<i32>()
                .map(|s| s.map(|v| ((v as f64) * scale) as f32))
                .collect::<std::result::Result<_, _>>()?;
            downmix_channels(&samples, ch)
        }
        (fmt, bits) => bail!("Unsupported WAV format {:?} ({}-bit) in {}", fmt, bits, path.display()),
    };
    Ok((raw_mono, sr))
}

fn downmix_channels(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.to_vec();
    }
    let inv = 1.0 / (channels as f32);
    interleaved
        .chunks_exact(channels)
        .map(|frm| frm.iter().copied().sum::<f32>() * inv)
        .collect()
}

/// High-precision windowed-sinc resampler to target sample rate (e.g. `48,000 Hz`).
pub fn resample_sinc_mono(input: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if src_sr == dst_sr || input.is_empty() {
        return input.to_vec();
    }
    let ratio = (dst_sr as f64) / (src_sr as f64);
    let out_len = ((input.len() as f64) * ratio).round() as usize;
    if out_len == 0 {
        return Vec::new();
    }

    let cutoff = ratio.min(1.0) * 0.94;
    let half_zeros = 24usize;
    let radius = (half_zeros as f64) / cutoff;
    let in_len = input.len() as isize;
    let mut out = Vec::with_capacity(out_len);

    for i in 0..out_len {
        let center = (i as f64) / ratio;
        let left = (center - radius).floor() as isize;
        let right = (center + radius).ceil() as isize;
        let mut sum = 0.0f64;
        let mut w_sum = 0.0f64;
        for k in left..=right {
            let dist = center - (k as f64);
            let ad = dist.abs();
            if ad >= radius {
                continue;
            }
            let x = dist * cutoff;
            let sinc = if x.abs() < 1.0e-9 {
                1.0
            } else {
                let px = std::f64::consts::PI * x;
                px.sin() / px
            };
            // Blackman-Nuttall low-sidelobe window (>90 dB stopband attenuation)
            let u = 0.5 * (1.0 + dist / radius);
            let p2 = 2.0 * std::f64::consts::PI * u;
            let win = 0.3635819 - 0.4891775 * p2.cos() + 0.1365995 * (2.0 * p2).cos() - 0.0106411 * (3.0 * p2).cos();
            let w = sinc * win * cutoff;
            let idx = k.clamp(0, in_len - 1) as usize;
            sum += (input[idx] as f64) * w;
            w_sum += w;
        }
        out.push(if w_sum.abs() > 1.0e-12 { (sum / w_sum) as f32 } else { 0.0 });
    }
    out
}

/// Read WAV and resample to `48,000 Hz` mono `f32` if needed.
pub fn read_wav_48k_mono(path: &Path) -> Result<(Vec<f32>, u32)> {
    let (wav, sr) = read_wav_mono_f32(path)?;
    if sr == 48_000 {
        Ok((wav, sr))
    } else {
        Ok((resample_sinc_mono(&wav, sr, 48_000), sr))
    }
}

/// Write exact sample-level conserved `PCM16` WAV (no auto-gain rescaling so `harm + noise == mix`).
pub fn write_wav_pcm16(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::create(path, spec)
        .with_context(|| format!("failed to create WAV {}", path.display()))?;
    for &s in samples {
        let v = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
        writer.write_sample((v * 32767.0).round().clamp(-32768.0, 32767.0) as i16)?;
    }
    writer.finalize()?;
    Ok(())
}

/// Write exact sample-level conserved `Float32` WAV (`harm + noise == mix` down to float32 precision).
pub fn write_wav_f32(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut writer = WavWriter::create(path, spec)
        .with_context(|| format!("failed to create WAV {}", path.display()))?;
    for &s in samples {
        writer.write_sample(if s.is_finite() { s } else { 0.0 })?;
    }
    writer.finalize()?;
    Ok(())
}
