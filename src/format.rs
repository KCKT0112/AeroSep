use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

const MAGIC: &[u8; 8] = b"ASPM\x01\x00\x00\x00";

#[derive(Debug, Clone, Deserialize)]
pub struct AeroSepConfigMeta {
    #[serde(default = "default_sr")]
    pub sample_rate: u32,
    #[serde(default = "default_nfft")]
    pub n_fft: usize,
    #[serde(default = "default_hop")]
    pub hop_length: usize,
    #[serde(default = "default_win")]
    pub win_length: usize,
    #[serde(default = "default_bins")]
    pub active_bins: usize,
    #[serde(default = "default_fold")]
    pub fold_factor: usize,
    #[serde(default = "default_base_ch")]
    pub base_channels: usize,
    #[serde(default = "default_fine_ch")]
    pub fine_channels: usize,
}

fn default_sr() -> u32 { 48_000 }
fn default_nfft() -> usize { 2048 }
fn default_hop() -> usize { 480 }
fn default_win() -> usize { 1920 }
fn default_bins() -> usize { 1024 }
fn default_fold() -> usize { 16 }
fn default_base_ch() -> usize { 64 }
fn default_fine_ch() -> usize { 16 }

#[derive(Debug, Clone, Deserialize)]
pub struct TensorEntryMeta {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub offset: usize,
    pub nbytes: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AspmHeader {
    pub format: String,
    pub quant: String,
    pub step: usize,
    pub model_config: AeroSepConfigMeta,
    pub tensors: Vec<TensorEntryMeta>,
}

pub struct LoadedTensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

pub struct AspmArchive {
    pub header: AspmHeader,
    tensors: HashMap<String, LoadedTensor>,
}

#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127u32 - 14u32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

impl AspmArchive {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = fs::read(path).with_context(|| format!("failed to read model file {}", path.display()))?;
        if raw.len() < 16 || &raw[0..8] != MAGIC {
            bail!("Invalid ASPM model header in {}", path.display());
        }
        let hdr_len = u64::from_le_bytes(raw[8..16].try_into().unwrap()) as usize;
        if 16 + hdr_len > raw.len() {
            bail!("Truncated ASPM JSON header in {}", path.display());
        }
        let header: AspmHeader = serde_json::from_slice(&raw[16..16 + hdr_len])
            .with_context(|| "failed to parse ASPM JSON header")?;
        let blob_start = ((16 + hdr_len + 63) / 64) * 64;
        if blob_start > raw.len() {
            bail!("Truncated ASPM tensor payload");
        }
        let blob = &raw[blob_start..];

        let mut tensors = HashMap::with_capacity(header.tensors.len());
        for meta in &header.tensors {
            let end = meta.offset.checked_add(meta.nbytes).context("tensor offset overflow")?;
            if end > blob.len() {
                bail!("Tensor {} exceeds file bounds ({} > {})", meta.name, end, blob.len());
            }
            let slice = &blob[meta.offset..end];
            let numel: usize = meta.shape.iter().copied().product();
            let mut data = Vec::with_capacity(numel);

            match meta.dtype.as_str() {
                "f32" => {
                    if slice.len() != numel * 4 {
                        bail!("f32 size mismatch for {}", meta.name);
                    }
                    for ch in slice.chunks_exact(4) {
                        data.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                    }
                }
                "f16" => {
                    if slice.len() != numel * 2 {
                        bail!("f16 size mismatch for {}", meta.name);
                    }
                    for ch in slice.chunks_exact(2) {
                        data.push(f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
                    }
                }
                "q8_0" => {
                    if numel % 32 != 0 || slice.len() != (numel / 32) * 34 {
                        bail!("q8_0 size mismatch for {}", meta.name);
                    }
                    for blk in slice.chunks_exact(34) {
                        let scale = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                        for &qb in &blk[2..34] {
                            data.push((qb as i8 as f32) * scale);
                        }
                    }
                }
                other => bail!("Unsupported tensor dtype `{}` on {}", other, meta.name),
            }
            tensors.insert(meta.name.clone(), LoadedTensor { shape: meta.shape.clone(), data });
        }

        Ok(Self { header, tensors })
    }

    pub fn get(&self, name: &str) -> Result<&LoadedTensor> {
        self.tensors
            .get(name)
            .with_context(|| format!("Missing tensor `{}` in ASPM archive", name))
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn get_1d(&self, name: &str, expected_len: usize) -> Result<Vec<f32>> {
        let t = self.get(name)?;
        if t.data.len() != expected_len {
            bail!("Tensor `{}` expected len {}, got {:?}", name, expected_len, t.shape);
        }
        Ok(t.data.clone())
    }
}
