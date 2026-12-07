<div align="center">

# AeroSep

**48 kHz Full-Band Dual-Mode Harmonic-Noise Vocal Separator**  
*Zero-DLL Pure-Rust Native Inference Engine (`2.5 MB` Mixed-Precision `Q8_0` / `4.5 MB` `FP16` / `8.8 MB` `ONNX`)*

[![Sample Rate](https://img.shields.io/badge/Audio-48%2C000%20Hz%20(0–24%20kHz)-0969da)](#1-overview--highlights)
[![Runtime](https://img.shields.io/badge/Inference-100%25%20Pure%20Rust%20(Zero%20DLLs)-dea584)](#4-quick-start-cli--rust-library)
[![Model Size](https://img.shields.io/badge/Weights-2.5%20MB%20(Q8__0)%20%7C%204.5%20MB%20(FP16)-2da44e)](#5-pretrained-weights)
[![Code License](https://img.shields.io/badge/Code%20License-MIT-brightgreen)](./LICENSE)

</div>

---

## 1. Overview & Highlights

**AeroSep** is a lightweight, full-band `48,000 Hz` (`0–24 kHz`) **Harmonic-Noise Vocal Separator** built for Singing Voice Synthesis (SVS), Singing Voice Conversion (SVC), and dual-plane neural source-filter vocoding (such as [**AeroNHV**](https://github.com/KCKT0112/AeroNHV)). Given a mono vocal recording $x[n]$, AeroSep predicts the periodic glottal harmonic waveform $x_{\text{harm}}[n]$ via a bounded complex STFT mask and recovers the aperiodic breath, aspiration, and consonant component by exact sample-level waveform conservation:

$$x_{\text{noise}}[n] = x[n] - x_{\text{harm}}[n], \qquad x_{\text{harm}}[n] + x_{\text{noise}}[n] \equiv x[n]$$

- **Lossless `16x` Frequency Space-to-Depth + Native `1024`-Bin Comb Refiner**: Instead of compressing STFT frequency bins through a lossy 1D bottleneck (which smears narrow low-pitch harmonic combs) or running heavy multi-stage `BiLSTM` cascades (`HNSEP` `CascadedNet`, `56.2 MB`), AeroSep folds `1024` bins (`23.44 Hz/bin`) losslessly into `64 × 16` cache-resident subbands with parallel Global Harmonic Frequency Mixers and a final native `1024`-bin (`23.44 Hz`) depthwise-separable comb refinement head.
- **Dual-Mode Operation (`F0`-Guided & Pure Blind)**: Trained jointly with optional `F0` harmonic-comb phase conditioning **and** `F0 = None` blind dropout + octave-error perturbation. Achieves **`30.75 dB`** validation Harmonic SDR with `F0` and **`30.65 dB`** in pure blind mode (`0.10 dB` gap), making it immune to pitch-tracking errors on expressive or wild recordings.
- **True `48 kHz` (`0–24 kHz`) Domain Alignment with AeroNHV**: Supervised with hybrid real singing stems + exact `48 kHz` [**AeroNHV**](https://github.com/KCKT0112/AeroNHV) dual-plane synthesis and 5-band `[0–4.8–9.6–14.4–19.2–24.0 kHz]` aperiodicity (`BAP5`) alignment, eliminating `44.1 kHz` Nyquist cutoff mismatch without vocoder retraining.
- **100% Pure-Rust Native Engine (`aerosep-infer`)**: Zero Python, zero PyTorch, and zero `onnxruntime.dll` / C++ runtime dependencies. Compiles to a single standalone executable (`~2.3 MB`) with **AVX2 + FMA** SIMD, **Rayon** multi-core parallelism, `< 12 ms` cold load time, and built-in arbitrary sample-rate WAV resampling (`20x+` real-time on desktop CPU, `292x` real-time on CUDA GPU).

> **Note on Open-Source Scope**: This repository releases the **complete standalone Pure-Rust inference library, CLI, and weight-packing toolchain**. Pretrained weights (`.aspm`, `.onnx`, and `.ckpt` formats) are provided on the GitHub Releases page.

---

## 2. Visual Full-Band Decomposition (`0 – 24 kHz`)

![AeroSep 48 kHz Harmonic-Noise Decomposition](./assets/aerosep_decomposition.png)

---

## 3. Architecture & Quantitative Benchmark vs. `HNSEP`

### 3.1 Inference Architecture

```text
48,000 Hz Mono Waveform x[n]  (+ Optional F0 Contour)
   │
   ├──► STFT (n_fft = 2048, hop = 480 [100 Hz], win = 1920) ──► 1025 Complex Bins (0–24 kHz)
   │       │
   │       ├──► Power-Compressed Complex + Log-Mag + Optional 2π·f/F0 Harmonic Comb  [6 × 1024 × T]
   │       │       │
   │       │       ├──► Lossless 16× Space-to-Depth Fold  [96 × 64 × T]
   │       │       │       │
   │       │       │       └──► 3-Scale Depthwise-Separable U-Net + Global Harmonic Frequency Mixers
   │       │       │               (64 ──► 32 ──► 16 ──► 32 ──► 64, dilated temporal context)
   │       │       │                       │
   │       │       └──► 1:1 Fine-Bin Skip ─┴──► Depth-to-Space Unfold + 1024-Bin Comb Refiner (5×3 DW)
   │       │                                       │
   │       └──────────────────────────────► Bounded Complex Mask tanh(|M|)·M/|M| ──► iSTFT ──► x_harm[n]
   │                                                                                              │
   └───────────────────────────────────────────────────────────────────────────────► ( − ) ◄──────┘
                                                                                       │
                                                                                       ▼
                                                                           Exact Residual x_noise[n]
```

### 3.2 Speed & Footprint Comparison (`10.0s` `48 kHz` Audio)

| Model & Runtime | Params / Size | Bandwidth | CPU 1-Thread | CPU 8-Threads | CUDA GPU | `SNR` vs. `FP32` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`HNSEP`** (`CascadedNet`, PyTorch) | `14.74M` / `56.23 MB` | 44.1k migrated | `1.28x` RT (`7.84s`) | `4.09x` RT (`2.45s`) | `76.5x` RT (`130.7 ms`) | — |
| **AeroSep v1.0** (`ONNX` + ORT) | `2.19M` / `8.79 MB` | **True `0–24 kHz`** | **`9.02x` RT (`1.11s`)** | **`20.46x` RT (`488.7 ms`)** | **`292.7x` RT (`34.2 ms`)** | `> 140 dB` |
| **AeroSep v1.0 (`FP16` Pure Rust)** | **`2.19M` / `4.48 MB`** | **True `0–24 kHz`** | Zero-DLL Rust | **`18.1x–19.6x` RT** | — | **`69.96 dB`** |
| **AeroSep v1.0 (`Q8_0` Pure Rust)** | **`2.19M` / `2.51 MB`** | **True `0–24 kHz`** | **Zero-DLL Rust** | **`18.7x–20.1x` RT** | — | **`63.07 dB`** |

- **7.1x faster single-thread CPU / 5.0x faster multi-thread CPU / 22.4x smaller footprint** than `HNSEP`, with `< 12 ms` model startup and zero external shared libraries.

### 3.3 End-to-End [`AeroNHV v1.0`](https://github.com/KCKT0112/AeroNHV) Vocoder Parity (Zero Vocoder Retraining)

Evaluated by feeding `HNSEP`, `AeroSep (F0-Guided)`, and `AeroSep (Blind)` outputs into the `48 kHz` acoustic feature extractor and synthesizing through **AeroNHV v1.0** against ground-truth `48 kHz` recordings:

| Singing Test Set | `Harmonic SDR` (vs. `HNSEP`) | `HNSEP → AeroNHV` (`MCD` / `10–24k HF-LSD` ↓) | **`AeroSep (F0) → AeroNHV`** (`MCD` / `10–24k HF-LSD` ↓) | **`AeroSep (Blind) → AeroNHV`** (`MCD` / `10–24k HF-LSD` ↓) |
| :--- | :---: | :---: | :---: | :---: |
| **Breathy Female Singing** | `29.34 dB` | `1.109 dB` / `7.844 dB` | **`1.110 dB` / `7.835 dB`** | `1.117 dB` / `7.842 dB` |
| **High Falsetto & Vibrato** | `29.84 dB` | `1.063 dB` / `8.012 dB` | **`1.050 dB` / `7.971 dB`** | **`1.049 dB` / `7.977 dB`** |
| **Low Male & Mixed Voice** | `33.40 dB` | `0.898 dB` / `7.957 dB` | **`0.889 dB` / `7.922 dB`** | **`0.891 dB` / `7.945 dB`** |
| **Out-of-Domain 25.6s J-Pop** | `25.73 dB` | `1.039 dB` / `7.895 dB` | `1.067 dB` / **`7.878 dB`** | `1.067 dB` / **`7.870 dB`** |

---

## 4. Quick Start (CLI & Rust Library)

### 4.1 Build Standalone Binary from Source

Requires Rust `1.75+` (`cargo`):

```bash
git clone https://github.com/KCKT0112/AeroSep.git
cd AeroSep
cargo build --release
```

Place `aerosep_48k_q8.aspm` (or `aerosep_48k_fp16.aspm`) inside `./models/`.

### 4.2 Command-Line Separation

```bash
# 1. Pure blind separation (no F0 needed; auto-resamples any WAV to 48 kHz and writes <stem>_harm.wav + <stem>_noise.wav)
./target/release/aerosep-infer --input vocal.wav

# 2. Explicit output paths (supports .wav or 1D float32 .npy)
./target/release/aerosep-infer \
  --model models/aerosep_48k_q8.aspm \
  --input vocal.wav \
  --out-harm vocal_harm.wav \
  --out-noise vocal_noise.wav

# 3. Optional F0-guided separation (200 Hz hop=240 or 100 Hz hop=480 .npy contour)
./target/release/aerosep-infer \
  --input vocal.wav \
  --f0 vocal_f0_200hz.npy \
  --f0-hop 240 \
  --out-harm vocal_harm.wav \
  --out-noise vocal_noise.wav

# 4. Batch directory separation
./target/release/aerosep-infer --input ./raw_vocals --output-dir ./separated_stems
```

### 4.3 Embed as a Pure-Rust Crate

```rust
use aerosep::{wav, SeparationOptions, Separator};
use std::path::Path;

fn main() -> anyhow::Result<()> {
    let sep = Separator::load(Path::new("models/aerosep_48k_q8.aspm"))?;
    let (wav_48k, _orig_sr) = wav::read_wav_48k_mono(Path::new("vocal.wav"))?;

    // Pass `None` for blind mode, or `Some(&f0_slice)` for F0-guided mode
    let out = sep.separate(&wav_48k, None, &SeparationOptions::default())?;
    wav::write_wav_f32(Path::new("vocal_harm.wav"), &out.harmonic, out.sample_rate)?;
    wav::write_wav_f32(Path::new("vocal_noise.wav"), &out.noise, out.sample_rate)?;
    Ok(())
}
```

---

## 5. Pretrained Weights

Pretrained checkpoints are packaged **separately** on the [**GitHub Releases**](https://github.com/KCKT0112/AeroSep/releases) page:

| Package Archive | Format & Precision | Size | Intended Use |
| :--- | :--- | :---: | :--- |
| **`AeroSep-48k-v1.0-aspm-q8.zip`** | `.aspm` Mixed-Precision `Q8_0` (`63.1 dB` SNR) | **`~2.3 MB`** | **Recommended default** for `aerosep-infer` CLI & `AeroNHV` |
| **`AeroSep-48k-v1.0-aspm-fp16.zip`** | `.aspm` Lossless `FP16` (`70.0 dB` SNR) | **`~4.1 MB`** | Archival / reference Pure-Rust CPU inference |
| **`AeroSep-48k-v1.0-onnx.zip`** | Dynamic-axis `ONNX` (`opset 17`, `FP32`) | **`~8.1 MB`** | ONNX Runtime / CUDA / DirectML / CoreML deployment |
| **`AeroSep-48k-v1.0-ckpt.zip`** | PyTorch `.ckpt` (`aerosep_48k_v1_ema.ckpt`) | **`~8.2 MB`** | Standalone `FP32` EMA weights (re-packing / research) |
| **`AeroSep-48k-v1.0-win-x64-bin.zip`** | Windows x64 Standalone Executable (`aerosep-infer.exe`) | **`~1.0 MB`** | Zero-DLL prebuilt CLI binary (AVX2+FMA & Rayon) |

To pack a PyTorch `.ckpt` into `.aspm` yourself:

```bash
python scripts/pack_ckpt.py --ckpt aerosep_48k_v1_ema.ckpt --out models/aerosep_48k_q8.aspm --quant q8
python scripts/pack_ckpt.py --ckpt aerosep_48k_v1_ema.ckpt --out models/aerosep_48k_fp16.aspm --quant fp16
```

---

## 6. Training Data & Acknowledgments

- [**GTSinger**](https://github.com/GTSinger/GTSinger) for the 48 kHz multi-technique singing corpus. Pretrained weights are subject to the [GTSinger dataset license terms](https://github.com/GTSinger/GTSinger) (non-commercial research use unless otherwise authorized).
- [**HNSEP**](https://github.com/yxlllc/vocal-remover) (`CascadedNet`) and [**AeroNHV**](https://github.com/KCKT0112/AeroNHV) for hybrid harmonic-noise supervision.

---

## 7. License

- **Source Code (`src/`, `scripts/`, `Cargo.toml`)**: Licensed under the [MIT License](./LICENSE).
- **Pretrained Model Weights (`.aspm`, `.onnx`, `.ckpt`)**: Subject to the non-commercial research terms of the underlying **GTSinger** corpus.
