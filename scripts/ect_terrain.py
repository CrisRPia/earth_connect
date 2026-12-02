"""Shared ECT1/ECT2/ECT3 terrain encoding & decoding helpers for Earth Connect asset scripts."""

from __future__ import annotations

import gzip
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ECT2_MAGIC = 0x45435432
ECT3_MAGIC = 0x45435433
ECT2_FLAG_DELTA_SHUFFLE = 1
ECT2_FLAG_POLAR_SMOOTHED = 2
ECT2_FLAG_COAST = 4


def _delta_zigzag_u16(codes: np.ndarray) -> bytes:
    pred = np.empty_like(codes, dtype=np.int32)
    pred[0, 0] = 32768
    pred[0, 1:] = codes[0, :-1]
    pred[1:, 0] = codes[:-1, 0]
    pred[1:, 1:] = (codes[1:, :-1].astype(np.int32) + codes[:-1, 1:].astype(np.int32)) >> 1
    delta = (codes.astype(np.int32) - pred) & 0xFFFF
    signed = np.where(delta >= 32768, delta - 65536, delta).astype(np.int32)
    zz = ((signed << 1) ^ (signed >> 31)) & 0xFFFF
    return (zz >> 8).astype(np.uint8).tobytes() + (zz & 0xFF).astype(np.uint8).tobytes()


def _delta_zigzag_u8(channel: np.ndarray) -> bytes:
    pred = np.empty_like(channel, dtype=np.int32)
    pred[0, 0] = 128
    pred[0, 1:] = channel[0, :-1]
    pred[1:, 0] = channel[:-1, 0]
    pred[1:, 1:] = (channel[1:, :-1].astype(np.int32) + channel[:-1, 1:].astype(np.int32)) >> 1
    delta = (channel.astype(np.int32) - pred) & 0xFF
    signed = np.where(delta >= 128, delta - 256, delta).astype(np.int32)
    return (((signed << 1) ^ (signed >> 31)) & 0xFF).astype(np.uint8).tobytes()


def _undelta_zigzag_u8(buf: bytes, height: int, width: int) -> np.ndarray:
    zz = np.frombuffer(buf, dtype=np.uint8).reshape(height, width).astype(np.int32)
    signed = ((zz >> 1) ^ -(zz & 1)).tolist()
    out = np.empty((height, width), dtype=np.uint8)
    prev_row: list[int] | None = None
    for y in range(height):
        srow = signed[y]
        cur = [0] * width
        if prev_row is None:
            left = (128 + srow[0]) & 0xFF
            cur[0] = left
            for x in range(1, width):
                left = (left + srow[x]) & 0xFF
                cur[x] = left
        else:
            left = (prev_row[0] + srow[0]) & 0xFF
            cur[0] = left
            for x in range(1, width):
                left = (((left + prev_row[x]) >> 1) + srow[x]) & 0xFF
                cur[x] = left
        out[y] = cur
        prev_row = cur
    return out


def _undelta_zigzag_u16(buf: bytes, height: int, width: int) -> np.ndarray:
    count = height * width
    hi = np.frombuffer(buf, dtype=np.uint8, count=count, offset=0).astype(np.int32)
    lo = np.frombuffer(buf, dtype=np.uint8, count=count, offset=count).astype(np.int32)
    zz = ((hi << 8) | lo).reshape(height, width)
    signed = ((zz >> 1) ^ -(zz & 1)).tolist()
    out = np.empty((height, width), dtype=np.uint16)
    prev_row: list[int] | None = None
    for y in range(height):
        srow = signed[y]
        cur = [0] * width
        if prev_row is None:
            left = (32768 + srow[0]) & 0xFFFF
            cur[0] = left
            for x in range(1, width):
                left = (left + srow[x]) & 0xFFFF
                cur[x] = left
        else:
            left = (prev_row[0] + srow[0]) & 0xFFFF
            cur[0] = left
            for x in range(1, width):
                left = (((left + prev_row[x]) >> 1) + srow[x]) & 0xFFFF
                cur[x] = left
        out[y] = cur
        prev_row = cur
    return out


def _zstd_compress(payload: bytes, zstd_level: int = 19) -> bytes:
    proc = subprocess.run(
        [
            "zstd",
            f"-{zstd_level}",
            "-T0",
            "--content-size",
            f"--stream-size={len(payload)}",
            "-q",
            "-c",
        ],
        input=payload,
        capture_output=True,
        check=True,
    )
    return proc.stdout


def encode_ect2(
    code: np.ndarray, zstd_level: int = 19, *, coast_u8: np.ndarray | None = None, polar_smoothed: bool = False
) -> bytes:
    """Encode uint16 elevation codes (metres + 32768) and an optional uint8 coast channel."""
    height, width = code.shape
    flags = ECT2_FLAG_DELTA_SHUFFLE
    payload = _delta_zigzag_u16(code)
    if coast_u8 is not None:
        flags |= ECT2_FLAG_COAST
        payload += _delta_zigzag_u8(coast_u8)
    if polar_smoothed:
        flags |= ECT2_FLAG_POLAR_SMOOTHED
    header = struct.pack(">I", ECT2_MAGIC) + struct.pack("<III", width, height, flags)
    return header + _zstd_compress(payload, zstd_level)


def encode_ect2_with_coast(code: np.ndarray, coast_u8: np.ndarray, zstd_level: int = 19) -> bytes:
    return encode_ect2(code, zstd_level, coast_u8=coast_u8)


def encode_ect3(
    code: np.ndarray,
    *,
    coast_u8: np.ndarray | None = None,
    polar_smoothed: bool = False,
    quality: int = 84,
    speed: int = 4,
    zstd_level: int = 19,
) -> bytes:
    """Encode uint16 elevation codes (metres + 32768) as ECT3 (10-bit monochrome AV1 + optional lossless Zstd coast)."""
    height, width = code.shape
    elev = code.astype(np.float32) - 32768.0
    min_elev = float(elev.min())
    max_elev = float(elev.max())
    span = max(max_elev - min_elev, 1.0)
    q16 = np.clip(np.rint(((elev - min_elev) / span) * 65535.0), 0, 65535).astype(np.uint16)

    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "elev.png"
        outp = Path(td) / "elev.avif"
        Image.fromarray(q16).save(inp)
        subprocess.run(
            [
                "avifenc",
                "-c",
                "aom",
                "-q",
                str(quality),
                "-s",
                str(speed),
                "-d",
                "10",
                "-y",
                "400",
                "--range",
                "full",
                "-j",
                "all",
                str(inp),
                str(outp),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        avif_bytes = outp.read_bytes()

    flags = 0
    if polar_smoothed:
        flags |= ECT2_FLAG_POLAR_SMOOTHED
    coast_zstd = b""
    if coast_u8 is not None:
        flags |= ECT2_FLAG_COAST
        coast_zstd = _zstd_compress(_delta_zigzag_u8(coast_u8), zstd_level)

    header = struct.pack(">I", ECT3_MAGIC) + struct.pack(
        "<IIIffII", width, height, flags, min_elev, max_elev, len(avif_bytes), len(coast_zstd)
    )
    return header + avif_bytes + coast_zstd


def encode_ect3_with_coast(
    code: np.ndarray, coast_u8: np.ndarray, *, quality: int = 84, speed: int = 4, zstd_level: int = 19
) -> bytes:
    return encode_ect3(code, coast_u8=coast_u8, quality=quality, speed=speed, zstd_level=zstd_level)


def decode_ect2(raw: bytes) -> tuple[np.ndarray, np.ndarray | None, bool]:
    """Decode an ECT2 buffer into (uint16 codes, optional uint8 coast, polar_smoothed)."""
    if len(raw) < 16 or struct.unpack_from(">I", raw, 0)[0] != ECT2_MAGIC:
        raise ValueError("Invalid ECT2 terrain header")
    width, height, flags = struct.unpack_from("<III", raw, 4)
    payload = subprocess.run(["zstd", "-d", "-q", "-c"], input=raw[16:], capture_output=True, check=True).stdout
    count = width * height
    has_coast = bool(flags & ECT2_FLAG_COAST)
    polar_smoothed = bool(flags & ECT2_FLAG_POLAR_SMOOTHED)
    if flags & ECT2_FLAG_DELTA_SHUFFLE:
        codes = _undelta_zigzag_u16(payload[: count * 2], height, width)
        coast = _undelta_zigzag_u8(payload[count * 2 : count * 3], height, width) if has_coast else None
    elif has_coast:
        arr = np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 3)
        codes = (arr[:, :, 0].astype(np.uint16) << 8) | arr[:, :, 1].astype(np.uint16)
        coast = arr[:, :, 2].copy()
    else:
        arr = np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 2)
        codes = (arr[:, :, 0].astype(np.uint16) << 8) | arr[:, :, 1].astype(np.uint16)
        coast = None
    return codes, coast, polar_smoothed


def load_earth_coast(terrain_bin: Path) -> np.ndarray:
    """Decode (height, width) float32 signed coast distance (>0 inland, <0 ocean) from ECT3, ECT2, or legacy ECT1."""
    raw = terrain_bin.read_bytes()
    if len(raw) >= 32 and struct.unpack_from(">I", raw, 0)[0] == ECT3_MAGIC:
        width, height, flags, _min_e, _max_e, avif_len, coast_len = struct.unpack_from("<IIIffII", raw, 4)
        if not (flags & ECT2_FLAG_COAST) or coast_len == 0:
            raise ValueError(f"{terrain_bin} is ECT3 without a coast channel (flags={flags})")
        coast_frame = raw[32 + avif_len : 32 + avif_len + coast_len]
        coast_payload = subprocess.run(
            ["zstd", "-d", "-q", "-c"], input=coast_frame, capture_output=True, check=True
        ).stdout
        coast_u8 = _undelta_zigzag_u8(coast_payload, height, width)
        return (coast_u8.astype(np.float32) - 128.0) / 4.0
    if len(raw) >= 16 and struct.unpack_from(">I", raw, 0)[0] == ECT2_MAGIC:
        width, height, flags = struct.unpack_from("<III", raw, 4)
        if not (flags & ECT2_FLAG_COAST):
            raise ValueError(f"{terrain_bin} is ECT2 without a coast channel (flags={flags})")
        payload = subprocess.run(["zstd", "-d", "-q", "-c"], input=raw[16:], capture_output=True, check=True).stdout
        count = width * height
        if flags & ECT2_FLAG_DELTA_SHUFFLE:
            coast_u8 = _undelta_zigzag_u8(payload[count * 2 : count * 3], height, width)
        else:
            coast_u8 = np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 3)[:, :, 2]
        return (coast_u8.astype(np.float32) - 128.0) / 4.0
    unpacked = gzip.decompress(raw)
    if unpacked[:4] != b"ECT1":
        raise ValueError(f"Unexpected terrain header in {terrain_bin}: {unpacked[:4]!r}")
    width, height = struct.unpack_from("<II", unpacked, 4)
    rgba = np.frombuffer(unpacked, dtype=np.uint8, offset=12).reshape(height, width, 4)
    return (rgba[:, :, 2].astype(np.float32) - 128.0) / 4.0
