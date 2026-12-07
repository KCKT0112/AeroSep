pub mod format;
pub mod npy;
pub mod ops;
pub mod stft;
pub mod wav;

use crate::format::{AeroSepConfigMeta, AspmArchive};
use crate::ops::{
    concat_channels_hwc, detect_avx2, gelu, DepthwiseConv2d, PointwiseConv2d, ResConvBlock2d,
    StridedDownConv4x4, TransposeUpConv4x4,
};
use crate::stft::StftProcessor;
use anyhow::{bail, Result};
use rayon::prelude::*;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct SeparationOptions {
    /// Hop size (in 48kHz samples) of the optional `f0_hz` contour (`240` = 200 Hz, `480` = 100 Hz).
    pub f0_hop_size: usize,
    /// Chunk size in 48kHz samples for bounded-L3-cache streaming overlap-add (`default: 8s = 384,000`).
    pub chunk_samples: usize,
    /// Linear crossfade overlap in 48kHz samples between chunks (`default: 0.5s = 24,000`).
    pub overlap_samples: usize,
}

impl Default for SeparationOptions {
    fn default() -> Self {
        Self {
            f0_hop_size: 240,
            chunk_samples: 48_000 * 4,
            overlap_samples: 48_000 / 4,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SeparationOutput {
    pub sample_rate: u32,
    /// Deterministic periodic glottal/vocal harmonic component (`x_harm`).
    pub harmonic: Vec<f32>,
    /// Exact sample-conserved breath, aspiration & consonant component (`x_noise = x_mix - x_harm`).
    pub noise: Vec<f32>,
}

pub struct Separator {
    pub cfg: AeroSepConfigMeta,
    pub quant: String,
    stft: StftProcessor,
    bin_freqs: Vec<f32>,

    in_conv: PointwiseConv2d,
    enc1: Vec<ResConvBlock2d>,
    d1_conv: StridedDownConv4x4,
    enc2: Vec<ResConvBlock2d>,
    d2_conv: StridedDownConv4x4,
    mid: Vec<ResConvBlock2d>,
    up2: TransposeUpConv4x4,
    dec2_conv: PointwiseConv2d,
    dec2: Vec<ResConvBlock2d>,
    up1: TransposeUpConv4x4,
    dec1_conv: PointwiseConv2d,
    dec1: Vec<ResConvBlock2d>,

    sub_proj: PointwiseConv2d,
    sub_blk: ResConvBlock2d,
    sub_to_fine: PointwiseConv2d,

    fine_dw: DepthwiseConv2d,
    fine_pw1: PointwiseConv2d,
    fine_out: PointwiseConv2d,
}

impl Separator {
    /// Load a packed `.aspm` (`FP16` or mixed-precision `Q8_0`) AeroSep-48k model.
    pub fn load(path: &Path) -> Result<Self> {
        let arch = AspmArchive::load(path)?;
        let cfg = arch.header.model_config.clone();
        if cfg.active_bins % (cfg.fold_factor * 4) != 0 {
            bail!(
                "active_bins ({}) must be divisible by 4 * fold_factor ({})",
                cfg.active_bins,
                cfg.fold_factor
            );
        }
        let avx = detect_avx2();
        let stft = StftProcessor::new(cfg.n_fft, cfg.hop_length, cfg.win_length);
        let df = (cfg.sample_rate as f32) / (cfg.n_fft as f32);
        let bin_freqs: Vec<f32> = (0..cfg.active_bins).map(|k| (k as f32) * df).collect();

        let in_conv = PointwiseConv2d::from_archive(&arch, "in_conv", avx)?;
        let enc1 = vec![
            ResConvBlock2d::from_archive(&arch, "enc1.0", 1, avx)?,
            ResConvBlock2d::from_archive(&arch, "enc1.1", 2, avx)?,
        ];
        let d1_conv = StridedDownConv4x4::from_archive(&arch, "d1_conv", avx)?;
        let enc2 = vec![
            ResConvBlock2d::from_archive(&arch, "enc2.0", 1, avx)?,
            ResConvBlock2d::from_archive(&arch, "enc2.1", 2, avx)?,
            ResConvBlock2d::from_archive(&arch, "enc2.2", 4, avx)?,
        ];
        let d2_conv = StridedDownConv4x4::from_archive(&arch, "d2_conv", avx)?;
        let mid = vec![
            ResConvBlock2d::from_archive(&arch, "mid.0", 1, avx)?,
            ResConvBlock2d::from_archive(&arch, "mid.1", 2, avx)?,
            ResConvBlock2d::from_archive(&arch, "mid.2", 4, avx)?,
            ResConvBlock2d::from_archive(&arch, "mid.3", 8, avx)?,
        ];

        let up2 = TransposeUpConv4x4::from_archive(&arch, "up2", avx)?;
        let dec2_conv = PointwiseConv2d::from_archive(&arch, "dec2_conv", avx)?;
        let dec2 = vec![
            ResConvBlock2d::from_archive(&arch, "dec2.0", 1, avx)?,
            ResConvBlock2d::from_archive(&arch, "dec2.1", 2, avx)?,
        ];

        let up1 = TransposeUpConv4x4::from_archive(&arch, "up1", avx)?;
        let dec1_conv = PointwiseConv2d::from_archive(&arch, "dec1_conv", avx)?;
        let dec1 = vec![
            ResConvBlock2d::from_archive(&arch, "dec1.0", 1, avx)?,
            ResConvBlock2d::from_archive(&arch, "dec1.1", 1, avx)?,
        ];

        let sub_proj = PointwiseConv2d::from_archive(&arch, "sub_proj", avx)?;
        let sub_blk = ResConvBlock2d::from_archive(&arch, "sub_blk", 1, avx)?;
        let sub_to_fine = PointwiseConv2d::from_archive(&arch, "sub_to_fine", avx)?;

        let fine_dw = DepthwiseConv2d::from_archive(&arch, "fine_dw", 1, avx)?;
        let fine_pw1 = PointwiseConv2d::from_archive(&arch, "fine_pw1", avx)?;
        let fine_out = PointwiseConv2d::from_archive(&arch, "fine_out", avx)?;

        Ok(Self {
            quant: arch.header.quant.clone(),
            cfg,
            stft,
            bin_freqs,
            in_conv,
            enc1,
            d1_conv,
            enc2,
            d2_conv,
            mid,
            up2,
            dec2_conv,
            dec2,
            up1,
            dec1_conv,
            dec1,
            sub_proj,
            sub_blk,
            sub_to_fine,
            fine_dw,
            fine_pw1,
            fine_out,
        })
    }

    fn separate_chunk(&self, wav_48k: &[f32], f0_100hz: Option<&[f32]>) -> Vec<f32> {
        let n_len = wav_48k.len();
        if n_len == 0 {
            return Vec::new();
        }
        let (t_f, spec_re, spec_im) = self.stft.stft(wav_48k);
        let rem = (4 - (t_f % 4)) % 4;
        let t4 = t_f + rem;
        let f_bins = self.cfg.active_bins;
        let fold = self.cfg.fold_factor;
        let f_sub = f_bins / fold;
        let n_bins_full = self.stft.n_bins;

        // 1. Build `x_full [f_bins, t4, 6]`
        let mut f0_vec = vec![0.0f32; t4];
        if let Some(f0_s) = f0_100hz {
            let n_copy = f0_s.len().min(t4);
            f0_vec[..n_copy].copy_from_slice(&f0_s[..n_copy]);
        }
        let has_f0 = f0_100hz.is_some();

        let mut x_full = vec![0.0f32; f_bins * t4 * 6];
        x_full
            .par_chunks_mut(t4 * 6)
            .enumerate()
            .for_each(|(f, dst_f)| {
                let freq = self.bin_freqs[f];
                let sp_off = f * t_f;
                for t in 0..t4 {
                    let (re, im) = if t < t_f {
                        (spec_re[sp_off + t], spec_im[sp_off + t])
                    } else {
                        (0.0, 0.0)
                    };
                    let mag = (re * re + im * im + 1.0e-12).sqrt();
                    let inv_m = mag.max(1.0e-7).powf(-0.7);
                    let c_re = re * inv_m;
                    let c_im = im * inv_m;
                    let log_m = 0.2 * (mag + 1.0e-5).ln();

                    let (comb_c, comb_s, v_map) = if has_f0 && f0_vec[t] >= 40.0 {
                        let phase = 2.0 * std::f32::consts::PI * freq / f0_vec[t];
                        (phase.cos(), phase.sin(), 1.0)
                    } else {
                        (0.0, 0.0, 0.0)
                    };

                    let d = &mut dst_f[t * 6..(t + 1) * 6];
                    d[0] = c_re;
                    d[1] = c_im;
                    d[2] = log_m;
                    d[3] = comb_c;
                    d[4] = comb_s;
                    d[5] = v_map;
                }
            });

        // 2. Lossless Space-to-Depth fold: `x_full [f_bins, t4, 6] -> x_fold [f_sub, t4, 6 * fold]`
        // Matches PyTorch `x_full.view(B, 6, f_sub, fold, T).permute(0, 1, 3, 2, 4).reshape(B, 6*fold, f_sub, T)`
        let in_ch = 6 * fold;
        let mut x_fold = vec![0.0f32; f_sub * t4 * in_ch];
        x_fold
            .par_chunks_mut(t4 * in_ch)
            .enumerate()
            .for_each(|(fs, dst_sub)| {
                for fb in 0..fold {
                    let f = fs * fold + fb;
                    let src_row = &x_full[f * t4 * 6..(f + 1) * t4 * 6];
                    for t in 0..t4 {
                        let s = &src_row[t * 6..(t + 1) * 6];
                        let d = &mut dst_sub[t * in_ch..(t + 1) * in_ch];
                        for feat in 0..6 {
                            d[feat * fold + fb] = s[feat];
                        }
                    }
                }
            });

        // 3. U-Net Encoder + Bottleneck + Decoder
        let c1 = self.cfg.base_channels;
        let c2 = c1 * 2;
        let mut s1 = self.in_conv.forward(&x_fold, f_sub, t4, true);
        for blk in &self.enc1 {
            s1 = blk.forward(&s1, f_sub, t4);
        }

        let (f2, t2, mut s2) = self.d1_conv.forward(&s1, f_sub, t4, true);
        for blk in &self.enc2 {
            s2 = blk.forward(&s2, f2, t2);
        }

        let (f3, t3, mut h) = self.d2_conv.forward(&s2, f2, t2, true);
        for blk in &self.mid {
            h = blk.forward(&h, f3, t3);
        }

        let (uf2, ut2, up_h2) = self.up2.forward(&h, f3, t3);
        assert_eq!((uf2, ut2), (f2, t2));
        let cat2 = concat_channels_hwc(&up_h2, c2, &s2, c2, f2, t2);
        let mut h2 = self.dec2_conv.forward(&cat2, f2, t2, true);
        for blk in &self.dec2 {
            h2 = blk.forward(&h2, f2, t2);
        }

        let (uf1, ut1, up_h1) = self.up1.forward(&h2, f2, t2);
        assert_eq!((uf1, ut1), (f_sub, t4));
        let cat1 = concat_channels_hwc(&up_h1, c1, &s1, c1, f_sub, t4);
        let mut h1 = self.dec1_conv.forward(&cat1, f_sub, t4, true);
        for blk in &self.dec1 {
            h1 = blk.forward(&h1, f_sub, t4);
        }

        // 4. Subband skip fusion + Depth-to-Space unfold to 1024 fine bins
        let sub_cat = concat_channels_hwc(&h1, c1, &x_fold, in_ch, f_sub, t4);
        let h_sub = self.sub_proj.forward(&sub_cat, f_sub, t4, true);
        let h_sub = self.sub_blk.forward(&h_sub, f_sub, t4);
        let u_fold = self.sub_to_fine.forward(&h_sub, f_sub, t4, false); // [f_sub, t4, c_unfold * fold]

        let cf = self.cfg.fine_channels;
        let c_unfold = cf - 6;
        let uf_ch = c_unfold * fold;
        let mut f_in = vec![0.0f32; f_bins * t4 * cf];
        f_in.par_chunks_mut(fold * t4 * cf)
            .enumerate()
            .for_each(|(fs, dst_sub_fine)| {
                let uf_row = &u_fold[fs * t4 * uf_ch..(fs + 1) * t4 * uf_ch];
                for fb in 0..fold {
                    let f = fs * fold + fb;
                    let xf_row = &x_full[f * t4 * 6..(f + 1) * t4 * 6];
                    let dst_f = &mut dst_sub_fine[fb * t4 * cf..(fb + 1) * t4 * cf];
                    for t in 0..t4 {
                        let d = &mut dst_f[t * cf..(t + 1) * cf];
                        let u_t = &uf_row[t * uf_ch..(t + 1) * uf_ch];
                        for cu in 0..c_unfold {
                            d[cu] = u_t[cu * fold + fb];
                        }
                        d[c_unfold..cf].copy_from_slice(&xf_row[t * 6..(t + 1) * 6]);
                    }
                }
            });

        // 5. Native 1024-bin (23.4 Hz) seam-free comb refiner + bounded tanh complex mask
        let fd = self.fine_dw.forward(&f_in, f_bins, t4, true);
        let mut f_hid = self.fine_pw1.forward(&fd, f_bins, t4, false);
        f_hid
            .par_chunks_mut(t4 * cf)
            .zip(f_in.par_chunks(t4 * cf))
            .for_each(|(yh, x0)| {
                for (y, &xv) in yh.iter_mut().zip(x0.iter()) {
                    *y = gelu(*y + xv);
                }
            });
        let raw = self.fine_out.forward(&f_hid, f_bins, t4, false); // [f_bins, t4, 2]

        let mut sh_re = vec![0.0f32; n_bins_full * t_f];
        let mut sh_im = vec![0.0f32; n_bins_full * t_f];
        sh_re[..f_bins * t_f]
            .par_chunks_mut(t_f)
            .zip(sh_im[..f_bins * t_f].par_chunks_mut(t_f))
            .enumerate()
            .for_each(|(f, (dst_re, dst_im))| {
                let r_row = &raw[f * t4 * 2..(f + 1) * t4 * 2];
                let sp_off = f * t_f;
                for t in 0..t_f {
                    let mr_raw = r_row[t * 2];
                    let mi_raw = r_row[t * 2 + 1];
                    let m_mag = (mr_raw * mr_raw + mi_raw * mi_raw + 1.0e-12).sqrt();
                    let scale = m_mag.tanh() / (m_mag + 1.0e-8);
                    let mr = mr_raw * scale;
                    let mi = mi_raw * scale;
                    let sr = spec_re[sp_off + t];
                    let si = spec_im[sp_off + t];
                    dst_re[t] = sr * mr - si * mi;
                    dst_im[t] = sr * mi + si * mr;
                }
            });
        if f_bins == self.cfg.n_fft / 2 {
            // Replicate real mask gain onto Nyquist bin
            let last_f = f_bins - 1;
            let r_row = &raw[last_f * t4 * 2..(last_f + 1) * t4 * 2];
            let nyq_off = f_bins * t_f;
            for t in 0..t_f {
                let mr_raw = r_row[t * 2];
                let mi_raw = r_row[t * 2 + 1];
                let m_mag = (mr_raw * mr_raw + mi_raw * mi_raw + 1.0e-12).sqrt();
                let mr = mr_raw * (m_mag.tanh() / (m_mag + 1.0e-8));
                sh_re[nyq_off + t] = spec_re[nyq_off + t] * mr;
                sh_im[nyq_off + t] = 0.0;
            }
        }

        self.stft.istft(&sh_re, &sh_im, t_f, n_len)
    }

    /// Separate a `48,000 Hz` mono waveform into `(harmonic, noise)` with exact conservation `harmonic + noise == wav_48k`.
    /// Pass `f0_hz = None` for pure blind separation, or `Some(&f0)` for F0-guided separation.
    pub fn separate(
        &self,
        wav_48k: &[f32],
        f0_hz: Option<&[f32]>,
        opts: &SeparationOptions,
    ) -> Result<SeparationOutput> {
        let total = wav_48k.len();
        if total == 0 {
            return Ok(SeparationOutput {
                sample_rate: self.cfg.sample_rate,
                harmonic: Vec::new(),
                noise: Vec::new(),
            });
        }

        // Resample / decimate optional F0 contour onto 100 Hz (`hop = 480`) grid
        let f0_100: Option<Vec<f32>> = f0_hz.map(|f0_raw| {
            if f0_raw.is_empty() {
                return Vec::new();
            }
            if opts.f0_hop_size == 240 && self.cfg.hop_length == 480 {
                f0_raw.iter().step_by(2).copied().collect()
            } else if opts.f0_hop_size == self.cfg.hop_length {
                f0_raw.to_vec()
            } else {
                let n_dst = total / self.cfg.hop_length + 1;
                let max_i = (f0_raw.len() - 1) as f64;
                (0..n_dst)
                    .map(|i| {
                        let pos = if n_dst <= 1 {
                            0.0
                        } else {
                            (i as f64) * max_i / ((n_dst - 1) as f64)
                        };
                        f0_raw[pos.round() as usize]
                    })
                    .collect()
            }
        });

        let chunk = opts.chunk_samples.max(self.cfg.n_fft * 4);
        let overlap = opts.overlap_samples.min(chunk / 2);

        let harmonic = if total <= chunk {
            self.separate_chunk(wav_48k, f0_100.as_deref())
        } else {
            let step = chunk - overlap;
            let mut acc = vec![0.0f32; total];
            let mut weight = vec![0.0f32; total];
            let mut pos = 0usize;
            while pos < total {
                let end = (pos + chunk).min(total);
                let f0_sub = f0_100.as_ref().map(|f100| {
                    let fs = (pos / self.cfg.hop_length).min(f100.len());
                    let fe = (end / self.cfg.hop_length + 2).min(f100.len());
                    &f100[fs..fe]
                });
                let pred = self.separate_chunk(&wav_48k[pos..end], f0_sub);
                let seg_len = pred.len();
                for i in 0..seg_len {
                    let mut w = 1.0f32;
                    if pos > 0 && overlap > 0 && i < overlap && seg_len >= overlap {
                        w = (i as f32) / ((overlap - 1).max(1) as f32);
                    }
                    if end < total && overlap > 0 && i + overlap >= seg_len && seg_len >= overlap {
                        let rem_i = i + overlap - seg_len;
                        let wf = 1.0 - (rem_i as f32) / ((overlap - 1).max(1) as f32);
                        w = w.min(wf);
                    }
                    acc[pos + i] += pred[i] * w;
                    weight[pos + i] += w;
                }
                if end == total {
                    break;
                }
                pos += step;
            }
            for (a, &w) in acc.iter_mut().zip(weight.iter()) {
                if w > 1.0e-8 {
                    *a /= w;
                }
            }
            acc
        };

        let noise: Vec<f32> = wav_48k
            .iter()
            .zip(harmonic.iter())
            .map(|(&x, &h)| x - h)
            .collect();

        Ok(SeparationOutput {
            sample_rate: self.cfg.sample_rate,
            harmonic,
            noise,
        })
    }
}
