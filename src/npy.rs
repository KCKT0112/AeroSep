use anyhow::{bail, Context, Result};
use std::fs;
use std::io::Write;
use std::path::Path;

/// Read a 1D (or `[1, T]` / `[T, 1]`) little-endian `float32` `.npy` array.
pub fn read_npy_1d_f32(path: &Path) -> Result<Vec<f32>> {
    let raw = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    if raw.len() < 10 || &raw[0..6] != b"\x93NUMPY" {
        bail!("Not a valid NumPy .npy file: {}", path.display());
    }
    let major = raw[6];
    let (hdr_len, data_offset) = match major {
        1 => (u16::from_le_bytes([raw[8], raw[9]]) as usize, 10usize),
        2 | 3 => (u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize, 12usize),
        _ => bail!("Unsupported .npy version {}", major),
    };
    let payload_start = data_offset + hdr_len;
    if payload_start > raw.len() {
        bail!("Truncated .npy header in {}", path.display());
    }
    let hdr_str = std::str::from_utf8(&raw[data_offset..payload_start])
        .unwrap_or("")
        .trim();

    let is_f32 = hdr_str.contains("'<f4'") || hdr_str.contains("\"<f4\"") || hdr_str.contains("'f4'");
    let is_f64 = hdr_str.contains("'<f8'") || hdr_str.contains("\"<f8\"") || hdr_str.contains("'f8'");
    if !is_f32 && !is_f64 {
        bail!("Expected little-endian float32/float64 .npy file, got header: {}", hdr_str);
    }

    let shape = parse_npy_shape(hdr_str)?;
    let len = match shape.as_slice() {
        [n] => *n,
        [1, n] | [n, 1] => *n,
        _ => bail!("Expected 1D .npy array, got shape {:?}", shape),
    };

    let data_slice = &raw[payload_start..];
    let mut out = Vec::with_capacity(len);
    if is_f32 {
        let need = len * 4;
        if data_slice.len() < need {
            bail!("Truncated f32 .npy payload in {}", path.display());
        }
        for ch in data_slice[..need].chunks_exact(4) {
            out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
        }
    } else {
        let need = len * 8;
        if data_slice.len() < need {
            bail!("Truncated f64 .npy payload in {}", path.display());
        }
        for ch in data_slice[..need].chunks_exact(8) {
            out.push(f64::from_le_bytes(ch.try_into().unwrap()) as f32);
        }
    }
    Ok(out)
}

/// Write a 1D `float32` slice as a standard v1.0 `.npy` file.
pub fn write_npy_1d_f32(path: &Path, data: &[f32]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let dict = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': ({},), }}",
        data.len()
    );
    let base_len = 10 + dict.len() + 1;
    let pad_len = ((base_len + 63) / 64) * 64 - base_len;
    let hdr_len = dict.len() + pad_len + 1;

    let mut f = fs::File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    f.write_all(b"\x93NUMPY\x01\x00")?;
    f.write_all(&(hdr_len as u16).to_le_bytes())?;
    f.write_all(dict.as_bytes())?;
    if pad_len > 0 {
        f.write_all(&vec![b' '; pad_len])?;
    }
    f.write_all(b"\n")?;

    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    f.write_all(&bytes)?;
    Ok(())
}

fn parse_npy_shape(hdr: &str) -> Result<Vec<usize>> {
    let idx = hdr.find("shape").context("missing `shape` in .npy header")?;
    let after = &hdr[idx..];
    let lparen = after.find('(').context("missing `(` in .npy shape")?;
    let rparen = after[lparen..].find(')').context("missing `)` in .npy shape")? + lparen;
    let inner = &after[lparen + 1..rparen];
    let mut dims = Vec::new();
    for part in inner.split(',') {
        let s = part.trim();
        if !s.is_empty() {
            dims.push(s.parse::<usize>().with_context(|| format!("invalid dim `{}`", s))?);
        }
    }
    Ok(dims)
}
