#!/usr/bin/env python3
"""Quantize VoxCPM2 GGUF models for VoxGen while preserving sensitive layers.

Modes:
  acoustic-q8_0 : Quantize residual_lm.blk.*, locenc.blk.*, and locdit.blk.*
                  matrices from F16 -> Q8_0, keeping AudioVAE, FSQ, projections,
                  stop predictor, time MLPs, and all norms/biases in F16/F32.
  baselm-q4_0   : Quantize BaseLM blk.* matrices from F16/Q8_0 -> Q4_0, keeping
                  token_embd.weight, output.weight, norms, and RoPE factors intact.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
import sys
import time
import numpy as np

GGUF_MAGIC = 0x46554747
GGML_F32 = 0
GGML_F16 = 1
GGML_Q4_0 = 2
GGML_Q8_0 = 8


def _align_up(n: int, align: int) -> int:
    return (n + align - 1) // align * align


def _storage_bytes(dtype: int, elements: int) -> int:
    if dtype == GGML_F32:
        return elements * 4
    if dtype == GGML_F16:
        return elements * 2
    if dtype == GGML_Q4_0:
        assert elements % 32 == 0
        return (elements // 32) * 18
    if dtype == GGML_Q8_0:
        assert elements % 32 == 0
        return (elements // 32) * 34
    raise ValueError(f"Unsupported GGML dtype {dtype}")


def _parse_gguf(data: memoryview):
    magic, version, n_tensors, n_kv = struct.unpack_from("<IIQQ", data, 0)
    if magic != GGUF_MAGIC:
        raise ValueError("Not a GGUF file")
    pos = 24
    alignment = 32

    def read_str() -> str:
        nonlocal pos
        n = struct.unpack_from("<Q", data, pos)[0]
        pos += 8
        s = bytes(data[pos : pos + n]).decode("utf-8")
        pos += n
        return s

    scalar_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip_val(vt: int):
        nonlocal pos
        if vt == 8:
            return read_str()
        if vt == 9:
            et, cnt = struct.unpack_from("<IQ", data, pos)
            pos += 12
            if et == 8:
                for _ in range(cnt):
                    read_str()
            elif et in scalar_sizes:
                pos += cnt * scalar_sizes[et]
            else:
                for _ in range(cnt):
                    skip_val(et)
            return None
        if vt == 4:
            val = struct.unpack_from("<I", data, pos)[0]
            pos += 4
            return val
        if vt == 10:
            val = struct.unpack_from("<Q", data, pos)[0]
            pos += 8
            return val
        pos += scalar_sizes[vt]
        return None

    for _ in range(n_kv):
        key = read_str()
        vt = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        val = skip_val(vt)
        if key == "general.alignment" and isinstance(val, int) and val > 0:
            alignment = val

    kv_end = pos
    tensors = []
    for _ in range(n_tensors):
        name = read_str()
        nd = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        dims = list(struct.unpack_from(f"<{nd}Q", data, pos))
        pos += 8 * nd
        dtype, offset = struct.unpack_from("<IQ", data, pos)
        pos += 12
        elements = 1
        for d in dims:
            elements *= d
        nbytes = _storage_bytes(dtype, elements)
        tensors.append({
            "name": name,
            "dims": dims,
            "dtype": dtype,
            "offset": offset,
            "elements": elements,
            "bytes": nbytes,
        })

    data_offset = _align_up(pos, alignment)
    return version, alignment, kv_end, data_offset, tensors


def _dequant_to_f32(raw: memoryview, dtype: int, elements: int) -> np.ndarray:
    if dtype == GGML_F32:
        return np.frombuffer(raw, dtype="<f4").copy()
    if dtype == GGML_F16:
        return np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if dtype == GGML_Q8_0:
        n_blocks = elements // 32
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
        scales = arr[:, :2].copy().view("<f2").astype(np.float32)  # (n_blocks, 1)
        quants = arr[:, 2:].view(np.int8).astype(np.float32)       # (n_blocks, 32)
        return (scales * quants).reshape(elements)
    raise ValueError(f"Cannot dequantize dtype {dtype}")


def _quantize_q8_0(x_f32: np.ndarray) -> bytes:
    n_blocks = x_f32.size // 32
    blocks = x_f32.reshape(n_blocks, 32)
    amax = np.max(np.abs(blocks), axis=1)
    d_f16 = (amax / 127.0).astype("<f2")
    d_f32 = d_f16.astype(np.float32)
    inv_d = np.where(d_f32 > 0.0, 1.0 / d_f32, 0.0)
    q = np.clip(np.rint(blocks * inv_d[:, None]), -127, 127).astype(np.int8)
    out = np.empty((n_blocks, 34), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def _quantize_q4_0(x_f32: np.ndarray) -> bytes:
    """Exact GGML Q4_0 block packing: fp16 d (2B) + 16 nibble bytes (lo=0..15, hi=16..31)."""
    n_blocks = x_f32.size // 32
    blocks = x_f32.reshape(n_blocks, 32)
    idx = np.argmax(np.abs(blocks), axis=1)
    max_signed = blocks[np.arange(n_blocks), idx]
    d_f16 = (max_signed / -8.0).astype("<f2")
    d_f32 = d_f16.astype(np.float32)
    inv_d = np.where(d_f32 != 0.0, 1.0 / d_f32, 0.0)
    q = np.clip(np.floor(blocks * inv_d[:, None] + 8.5), 0, 15).astype(np.uint8)
    packed = (q[:, :16] & 0x0F) | ((q[:, 16:] & 0x0F) << 4)
    out = np.empty((n_blocks, 18), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:] = packed
    return out.tobytes()


def quantize_gguf(src: Path, dst: Path, mode: str) -> None:
    t0 = time.monotonic()
    raw_bytes = src.read_bytes()
    mv = memoryview(raw_bytes)
    _ver, alignment, kv_end, data_offset, tensors = _parse_gguf(mv)

    out_tensors = []
    payloads: list[bytes | memoryview] = []
    cur_offset = 0
    converted = 0
    saved_bytes = 0

    for t in tensors:
        name = t["name"]
        dims = t["dims"]
        dtype = t["dtype"]
        orig_slice = mv[data_offset + t["offset"] : data_offset + t["offset"] + t["bytes"]]

        target_dtype = dtype
        if mode == "acoustic-q8_0":
            if (
                dtype == GGML_F16
                and len(dims) == 2
                and dims[0] % 32 == 0
                and (
                    name.startswith("residual_lm.blk.")
                    or name.startswith("locenc.blk.")
                    or name.startswith("locdit.blk.")
                )
                and name.endswith(".weight")
            ):
                target_dtype = GGML_Q8_0
        elif mode == "baselm-q4_0":
            if (
                dtype in (GGML_F16, GGML_Q8_0)
                and len(dims) == 2
                and dims[0] % 32 == 0
                and name.startswith("blk.")
                and name.endswith(".weight")
            ):
                target_dtype = GGML_Q4_0
        else:
            raise ValueError(f"Unknown mode {mode}")

        if target_dtype != dtype:
            x = _dequant_to_f32(orig_slice, dtype, t["elements"])
            if target_dtype == GGML_Q8_0:
                new_bytes = _quantize_q8_0(x)
            else:
                new_bytes = _quantize_q4_0(x)
            converted += 1
            saved_bytes += len(orig_slice) - len(new_bytes)
            payload = new_bytes
        else:
            payload = orig_slice

        aligned_off = _align_up(cur_offset, alignment)
        out_tensors.append({
            "name": name,
            "dims": dims,
            "dtype": target_dtype,
            "offset": aligned_off,
            "bytes": len(payload),
        })
        payloads.append(payload)
        cur_offset = aligned_off + len(payload)

    # Build tensor info table
    table = bytearray()
    for t in out_tensors:
        nb = t["name"].encode("utf-8")
        table += struct.pack("<Q", len(nb))
        table += nb
        table += struct.pack("<I", len(t["dims"]))
        for d in t["dims"]:
            table += struct.pack("<Q", d)
        table += struct.pack("<IQ", t["dtype"], t["offset"])

    header_size = kv_end + len(table)
    new_data_offset = _align_up(header_size, alignment)

    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(mv[:kv_end])
        f.write(table)
        f.write(b"\x00" * (new_data_offset - header_size))
        written = 0
        for t, payload in zip(out_tensors, payloads):
            pad = t["offset"] - written
            if pad > 0:
                f.write(b"\x00" * pad)
                written += pad
            f.write(payload)
            written += len(payload)
    tmp.replace(dst)
    dt = time.monotonic() - t0
    print(
        f"[{mode}] {src.name} ({src.stat().st_size/1048576:.1f} MiB) -> "
        f"{dst.name} ({dst.stat().st_size/1048576:.1f} MiB) | "
        f"{converted} tensors quantized, -{saved_bytes/1048576:.1f} MiB in {dt:.1f}s"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["acoustic-q8_0", "baselm-q4_0"])
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    args = p.parse_args()
    quantize_gguf(args.src, args.dst, args.mode)


if __name__ == "__main__":
    main()
