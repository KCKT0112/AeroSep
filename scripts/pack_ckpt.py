from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import numpy as np
import torch

MAGIC = b"ASPM\x01\x00\x00\x00"


def encode_q8_0(arr_f32: np.ndarray) -> bytes:
    """Symmetric block-32 int8 quantization (`34` bytes per 32 floats: `f16` scale + 32 `i8`)."""
    flat = np.ascontiguousarray(arr_f32.reshape(-1), dtype=np.float32)
    assert flat.size % 32 == 0, f"Q8_0 requires size divisible by 32, got {flat.size}"
    blocks = flat.reshape(-1, 32)
    max_abs = np.max(np.abs(blocks), axis=1)
    scales = (max_abs / 127.0).astype(np.float16)
    scales_f32 = scales.astype(np.float32)
    inv = np.where(scales_f32 > 0.0, 1.0 / scales_f32, 0.0)[:, None]
    quants = np.clip(np.round(blocks * inv), -127.0, 127.0).astype(np.int8)

    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = scales.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = quants.view(np.uint8)
    return out.tobytes()


def fuse_conv_bn_dict(sd: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    """Analytically fuse all `(conv, bn)` pairs inside an unfused `AeroSepNet` `state_dict` in float64."""
    pairs = [
        ("in_conv", "in_bn"),
        ("d1_conv", "d1_bn"),
        ("d2_conv", "d2_bn"),
        ("dec2_conv", "dec2_bn"),
        ("dec1_conv", "dec1_bn"),
        ("sub_proj", "sub_bn"),
        ("fine_dw", "fine_bn"),
    ]
    for prefix in sorted({k.rsplit(".", 2)[0] for k in sd if ".dw.weight" in k}):
        pairs.append((f"{prefix}.dw", f"{prefix}.bn1"))
        pairs.append((f"{prefix}.pw1", f"{prefix}.bn2"))

    fused: dict[str, torch.Tensor] = {}
    consumed: set[str] = set()
    eps = 1.0e-5

    for conv_p, bn_p in pairs:
        w_key = f"{conv_p}.weight"
        rm_key = f"{bn_p}.running_mean"
        if w_key not in sd or rm_key not in sd:
            continue
        w = sd[w_key].detach().cpu().to(torch.float64)
        b = sd[f"{conv_p}.bias"].detach().cpu().to(torch.float64) if f"{conv_p}.bias" in sd else torch.zeros(w.shape[0], dtype=torch.float64)
        gamma = sd[f"{bn_p}.weight"].detach().cpu().to(torch.float64)
        beta = sd[f"{bn_p}.bias"].detach().cpu().to(torch.float64)
        mean = sd[rm_key].detach().cpu().to(torch.float64)
        var = sd[f"{bn_p}.running_var"].detach().cpu().to(torch.float64)

        scale = gamma / torch.sqrt(var + eps)
        w_shape = [w.shape[0]] + [1] * (w.ndim - 1)
        fused[w_key] = (w * scale.view(*w_shape)).to(torch.float32)
        fused[f"{conv_p}.bias"] = ((b - mean) * scale + beta).to(torch.float32)

        consumed.update({
            w_key,
            f"{conv_p}.bias",
            f"{bn_p}.weight",
            f"{bn_p}.bias",
            rm_key,
            f"{bn_p}.running_var",
            f"{bn_p}.num_batches_tracked",
        })

    for k, v in sd.items():
        if k in consumed or k.endswith("num_batches_tracked"):
            continue
        fused[k] = v.detach().cpu().to(torch.float32)

    return {k: np.ascontiguousarray(v.numpy(), dtype=np.float32) for k, v in sorted(fused.items())}


def select_dtype(name: str, arr: np.ndarray, quant: str) -> str:
    if name.endswith(".bias") or ".dw.weight" in name or name == "fine_dw.weight":
        return "f32"
    if quant == "f32":
        return "f32"
    if quant == "fp16":
        return "f16"
    if quant == "q8":
        # Keep tiny boundary & frequency-comb heads in lossless FP16, quantize dense inner kernels to Q8_0
        keep_fp16 = (
            name.startswith("in_conv.")
            or name.startswith("sub_to_fine.")
            or name.startswith("fine_")
            or ".freq_mix." in name
        )
        if keep_fp16 or arr.size % 32 != 0:
            return "f16"
        return "q8_0"
    raise ValueError(f"Unknown quant mode: {quant}")


def pack_checkpoint(ckpt_path: Path, out_path: Path, quant: str = "fp16") -> None:
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = raw.get("ema_model") or raw.get("state_dict") or raw.get("model") or raw
    model_cfg = raw.get("model_config") or {
        "sample_rate": 48_000,
        "n_fft": 2048,
        "hop_length": 480,
        "win_length": 1920,
        "active_bins": 1024,
        "fold_factor": 16,
        "base_channels": 64,
        "fine_channels": 16,
    }
    step = int(raw.get("step", 0))
    tensors = fuse_conv_bn_dict(sd)

    entries = []
    blob = bytearray()
    for name, arr in tensors.items():
        while len(blob) % 32 != 0:
            blob.append(0)
        dtype = select_dtype(name, arr, quant)
        if dtype == "f32":
            payload = arr.astype("<f4", copy=False).tobytes()
        elif dtype == "f16":
            payload = arr.astype("<f2", copy=False).tobytes()
        elif dtype == "q8_0":
            payload = encode_q8_0(arr)
        else:
            raise AssertionError(dtype)

        entries.append(
            {
                "name": name,
                "shape": list(arr.shape),
                "dtype": dtype,
                "offset": len(blob),
                "nbytes": len(payload),
            }
        )
        blob.extend(payload)

    header = {
        "format": "aerosep_aspm_v1",
        "quant": quant,
        "step": step,
        "model_config": model_cfg,
        "tensors": entries,
    }
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad_to_64 = ((16 + len(hdr_bytes) + 63) // 64) * 64 - (16 + len(hdr_bytes))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(b"\x00" * pad_to_64)
        f.write(blob)

    print(
        f"[pack_ckpt] Packed {len(entries)} tensors ({quant}) -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack AeroSep-48k .ckpt into standalone Pure-Rust .aspm archive")
    ap.add_argument("--ckpt", required=True, type=Path, help="Input aerosep_48k_ema.ckpt / aerosep_48k_fp16.ckpt")
    ap.add_argument("--out", required=True, type=Path, help="Output .aspm file path")
    ap.add_argument("--quant", choices=["q8", "fp16", "f32"], default="q8")
    args = ap.parse_args()
    pack_checkpoint(args.ckpt, args.out, quant=args.quant)


if __name__ == "__main__":
    main()
