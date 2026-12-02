#!/usr/bin/env python3
"""Repack Earth Connect's cold-start assets:
- Base terrains: ECT2 -> ECT3 (10-bit monochrome AV1 + lossless Zstd coast)
- Base textures: WebP -> AVIF (8K sky map, Moon & Mars albedo)
- Earth Score EPB2 chunks: physical re-quantization in-format (smaller download + smaller GPU VRAM)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
from PIL import Image

try:
    from .ect_terrain import ECT2_MAGIC, ECT3_MAGIC, decode_ect2, encode_ect3, load_earth_coast
except ImportError:
    from ect_terrain import ECT2_MAGIC, ECT3_MAGIC, decode_ect2, encode_ect3, load_earth_coast

ROOT = Path(__file__).resolve().parent.parent
WORLD_DIR = ROOT / "compute-data" / "world"
TEXTURES_DIR = ROOT / "public" / "textures"
REF_MANIFEST = ROOT / "tests" / "earth-score" / "reference" / "manifest.json"

EPB2_MAGIC = 0x32425045
EPB2_HEADER_BYTES = 64
BLOCK_SIZE = 128

# Target physical encodings for the 25 Earth Score columns.
# Every denominator is chosen so (code - origin) / denominator round-trips bit-exact in float32
# for all codes 1..65535, and temperature families share step/origin for EPB2 cross-column prediction.
TARGET_ENCODINGS: dict[str, dict[str, int | float]] = {
    "annual_precip_mm": {"origin": 1, "denominator": 0.25},  # 4 mm
    "bare_fraction": {"origin": 1, "denominator": 100},  # 1%
    "coldest_month_air_c": {"origin": 501, "denominator": 5},  # 0.2 °C (-100 °C min)
    "dominant_lithology_code": {"origin": 0, "denominator": 1},  # exact categorical
    "elevation_median_m": {"origin": 251, "denominator": 0.25},  # 4 m (-1000 m min)
    "landcover_valid_fraction": {"origin": 1, "denominator": 100},  # 1%
    "permafrost_fraction": {"origin": 1, "denominator": 100},  # 1%
    "permafrost_valid_fraction": {"origin": 1, "denominator": 100},  # 1%
    "permanent_snow_ice_fraction": {"origin": 1, "denominator": 100},  # 1%
    "relief_21km_m": {"origin": 1, "denominator": 0.25},  # 4 m
    "relief_5km_m": {"origin": 1, "denominator": 0.5},  # 2 m
    "slope_mean_deg": {"origin": 1, "denominator": 2},  # 0.5°
    "surface_day_c": {"origin": 751, "denominator": 5},  # 0.2 °C (-150 °C min)
    "surface_day_valid_fraction": {"origin": 1, "denominator": 50},  # 2%
    "surface_high_c": {"origin": 751, "denominator": 5},  # 0.2 °C
    "surface_low_c": {"origin": 751, "denominator": 5},  # 0.2 °C
    "surface_mean_c": {"origin": 751, "denominator": 5},  # 0.2 °C
    "surface_night_c": {"origin": 751, "denominator": 5},  # 0.2 °C
    "surface_night_valid_fraction": {"origin": 1, "denominator": 50},  # 2%
    "surface_paired_valid_fraction": {"origin": 1, "denominator": 50},  # 2%
    "surface_range_c": {"origin": 1, "denominator": 5},  # 0.2 °C
    "terrain_valid_fraction": {"origin": 1, "denominator": 100},  # 1%
    "tpi_21km_m": {"origin": 2501, "denominator": 0.5},  # 2 m (-5000 m min)
    "tpi_5km_m": {"origin": 5001, "denominator": 1},  # 1 m (-5000 m min)
    "warmest_month_air_c": {"origin": 501, "denominator": 5},  # 0.2 °C
}


def _zstd_decompress(data: bytes) -> bytes:
    return subprocess.run(["zstd", "-d", "-q", "-c"], input=data, capture_output=True, check=True).stdout


def _zstd_compress(data: bytes, level: int = 19) -> bytes:
    return subprocess.run(
        ["zstd", f"-{level}", "--content-size", f"--stream-size={len(data)}", "-q", "-c"],
        input=data,
        capture_output=True,
        check=True,
    ).stdout


def decode_epb2(raw: bytes) -> tuple[np.ndarray, dict]:
    """Decode an uncompressed EPB2 buffer into (fields, rows) uint16 array and header metadata."""
    hdr = struct.unpack_from("<16I", raw, 0)
    magic, block_size, rows, fields, packed_bytes, flags, lo_bytes, esc_count = hdr[:8]
    xcols = hdr[8:16]
    if magic != EPB2_MAGIC or block_size != BLOCK_SIZE or lo_bytes != rows * fields:
        raise ValueError(f"Invalid EPB2 header: magic={magic:#x} block_size={block_size} rows={rows} fields={fields}")
    lo_aligned = (lo_bytes + 3) & ~3
    lo = np.frombuffer(raw, dtype=np.uint8, count=lo_bytes, offset=EPB2_HEADER_BYTES)
    hi = np.frombuffer(raw, dtype="<u2", count=esc_count, offset=EPB2_HEADER_BYTES + lo_aligned)

    zz = lo.astype(np.uint32)
    esc_mask = lo == 255
    if int(esc_mask.sum()) != esc_count:
        raise ValueError(f"Escape count mismatch: {int(esc_mask.sum())} != {esc_count}")
    zz[esc_mask] = hi.astype(np.uint32)
    # unzigzag16
    delta = ((zz >> 1) ^ np.where((zz & 1) != 0, 0xFFFF, 0)) & 0xFFFF
    delta = delta.reshape(fields, rows).astype(np.uint16)

    # Per-128-row block cumulative sum mod 65536
    blocks = (rows + BLOCK_SIZE - 1) // BLOCK_SIZE
    pad = blocks * BLOCK_SIZE - rows
    if pad:
        padded = np.zeros((fields, blocks * BLOCK_SIZE), dtype=np.uint16)
        padded[:, :rows] = delta
        vals = np.cumsum(padded.reshape(fields, blocks, BLOCK_SIZE), axis=2, dtype=np.uint32) & 0xFFFF
        data = vals.reshape(fields, blocks * BLOCK_SIZE)[:, :rows].astype(np.uint16)
    else:
        vals = np.cumsum(delta.reshape(fields, blocks, BLOCK_SIZE), axis=2, dtype=np.uint32) & 0xFFFF
        data = vals.reshape(fields, rows).astype(np.uint16)

    if flags & 1:
        c_cold, c_day, c_high, c_low, c_mean, c_night, c_range, c_warm = xcols
        day = data[c_day].astype(np.uint32)
        night = data[c_night].astype(np.uint32)
        high = (day + data[c_high].astype(np.uint32)) & 0xFFFF
        low = (night + data[c_low].astype(np.uint32)) & 0xFFFF
        mean = (((day + night) >> 1) + data[c_mean].astype(np.uint32)) & 0xFFFF
        rng = (((high - low) & 0xFFFF) + data[c_range].astype(np.uint32)) & 0xFFFF
        warm = (data[c_cold].astype(np.uint32) + data[c_warm].astype(np.uint32)) & 0xFFFF
        data[c_high] = high.astype(np.uint16)
        data[c_low] = low.astype(np.uint16)
        data[c_mean] = mean.astype(np.uint16)
        data[c_range] = rng.astype(np.uint16)
        data[c_warm] = warm.astype(np.uint16)

    meta = {"rows": rows, "fields": fields, "packedBytes": packed_bytes, "flags": flags, "xcols": xcols}
    return data, meta


def compute_epb1_packed_bytes(data: np.ndarray) -> int:
    """Compute EPB1 packedBytes (tail block zero-padded to BLOCK_SIZE, matching the original EPB1/EPB2 packer)."""
    fields, rows = data.shape
    blocks = (rows + BLOCK_SIZE - 1) // BLOCK_SIZE
    total_blocks = fields * blocks
    total_words = 4 + 2 * total_blocks

    pad = blocks * BLOCK_SIZE - rows
    if pad:
        padded = np.zeros((fields, blocks * BLOCK_SIZE), dtype=np.uint16)
        padded[:, :rows] = data
        fb = padded.reshape(fields, blocks, BLOCK_SIZE)
    else:
        fb = data.reshape(fields, blocks, BLOCK_SIZE)

    missing = fb == 0
    has_missing = missing.any(axis=2)
    all_missing = missing.all(axis=2)
    mn = np.where(missing, 0xFFFF, fb).min(axis=2).astype(np.int32)
    mx = fb.max(axis=2).astype(np.int32)
    span = np.where(all_missing, 0, np.where(has_missing, (mx - mn) + 1, mx - mn))
    bits = np.zeros_like(span)
    nz = span > 0
    bits[nz] = np.floor(np.log2(span[nz].astype(np.float64))).astype(np.int32) + 1
    words = np.where(bits == 0, 0, (BLOCK_SIZE * bits + 31) >> 5)
    total_words += int(words.sum())

    return total_words * 4


def encode_epb2(data: np.ndarray, flags: int, xcols: tuple[int, ...]) -> tuple[bytes, int]:
    """Encode (fields, rows) uint16 array into uncompressed EPB2 bytes and exact EPB1 packedBytes."""
    fields, rows = data.shape
    packed_bytes = compute_epb1_packed_bytes(data)

    work = data.copy()
    if flags & 1:
        c_cold, c_day, c_high, c_low, c_mean, c_night, c_range, c_warm = xcols
        day = data[c_day].astype(np.uint32)
        night = data[c_night].astype(np.uint32)
        high = data[c_high].astype(np.uint32)
        low = data[c_low].astype(np.uint32)
        work[c_high] = ((high - day) & 0xFFFF).astype(np.uint16)
        work[c_low] = ((low - night) & 0xFFFF).astype(np.uint16)
        work[c_mean] = ((data[c_mean].astype(np.uint32) - ((day + night) >> 1)) & 0xFFFF).astype(np.uint16)
        work[c_range] = ((data[c_range].astype(np.uint32) - ((high - low) & 0xFFFF)) & 0xFFFF).astype(np.uint16)
        work[c_warm] = ((data[c_warm].astype(np.uint32) - data[c_cold].astype(np.uint32)) & 0xFFFF).astype(np.uint16)

    # Per-128-row block 1D delta mod 65536
    delta = np.empty_like(work)
    delta[:, 0] = work[:, 0]
    delta[:, 1:] = (work[:, 1:].astype(np.int32) - work[:, :-1].astype(np.int32)) & 0xFFFF
    # Reset delta at every block start (r % 128 == 0)
    delta[:, ::BLOCK_SIZE] = work[:, ::BLOCK_SIZE]

    d32 = delta.astype(np.int32)
    signed = np.where(d32 >= 32768, d32 - 65536, d32)
    zz = ((signed << 1) ^ (signed >> 31)) & 0xFFFF

    flat_zz = zz.ravel()
    esc_mask = flat_zz >= 255
    lo = np.where(esc_mask, 255, flat_zz).astype(np.uint8)
    hi = flat_zz[esc_mask].astype("<u2")

    lo_bytes = lo.size
    esc_count = hi.size
    lo_pad = ((lo_bytes + 3) & ~3) - lo_bytes
    hi_pad = ((esc_count * 2 + 3) & ~3) - esc_count * 2

    header = struct.pack(
        "<16I",
        EPB2_MAGIC,
        BLOCK_SIZE,
        rows,
        fields,
        packed_bytes,
        flags,
        lo_bytes,
        esc_count,
        *xcols,
    )
    raw = header + lo.tobytes() + (b"\x00" * lo_pad) + hi.tobytes() + (b"\x00" * hi_pad)
    return raw, packed_bytes


def requantize_codes(
    codes: np.ndarray, old_enc: dict[str, int | float], new_enc: dict[str, int | float], name: str
) -> np.ndarray:
    """Re-quantize non-zero uint16 codes from old_enc to new_enc with strict bounds verification."""
    if old_enc["origin"] == new_enc["origin"] and old_enc["denominator"] == new_enc["denominator"]:
        return codes.copy()
    valid = codes != 0
    if not valid.any():
        return codes.copy()
    old_o = float(old_enc["origin"])
    old_d = float(old_enc["denominator"])
    new_o = float(new_enc["origin"])
    new_d = float(new_enc["denominator"])

    # Compute lookup table over all 65536 possible u16 codes (fast + exact!)
    src_codes = np.arange(65536, dtype=np.float64)
    phys = (src_codes - old_o) / old_d
    mapped = np.rint(phys * new_d + new_o).astype(np.int64)
    mapped[0] = 0

    out = mapped[codes]
    valid_out = out[valid]
    mn, mx = int(valid_out.min()), int(valid_out.max())
    if mn < 1 or mx > 65535:
        raise ValueError(f"Column {name} re-quantized code out of [1..65535]: min={mn}, max={mx}")
    return out.astype(np.uint16)


def _repack_one_chunk(args: tuple[Path, list[str], list[dict], list[dict], int]) -> dict:
    chunk_path, columns, old_encs, new_encs, zstd_level = args
    orig_frame = chunk_path.read_bytes()
    orig_raw = _zstd_decompress(orig_frame)
    data, meta = decode_epb2(orig_raw)

    new_data = np.empty_like(data)
    for idx, col in enumerate(columns):
        new_data[idx] = requantize_codes(data[idx], old_encs[idx], new_encs[idx], col)

    new_raw, new_packed = encode_epb2(new_data, meta["flags"], meta["xcols"])
    # Self-verify roundtrip decode matches new_data bit-for-bit!
    check_data, check_meta = decode_epb2(new_raw)
    if not np.array_equal(check_data, new_data) or check_meta["packedBytes"] != new_packed:
        raise RuntimeError(f"EPB2 roundtrip verification failed for {chunk_path.name}")

    new_frame = _zstd_compress(new_raw, level=zstd_level)
    chunk_path.write_bytes(new_frame)
    return {
        "file": chunk_path.name,
        "rows": meta["rows"],
        "oldCompressed": len(orig_frame),
        "compressedBytes": len(new_frame),
        "oldPacked": meta["packedBytes"],
        "packedBytes": new_packed,
        "compressedSha256": hashlib.sha256(new_frame).hexdigest(),
        "packedSha256": hashlib.sha256(new_raw).hexdigest(),
    }


def verify_epb2_roundtrip() -> None:
    """Verify our EPB2 decoder/encoder reproduces existing chunks bit-for-bit with original encodings."""
    for name in ("chunk-00.zst", "chunk-09.zst", "chunk-35.zst"):
        raw = _zstd_decompress((WORLD_DIR / name).read_bytes())
        data, meta = decode_epb2(raw)
        rebuilt, packed_bytes = encode_epb2(data, meta["flags"], meta["xcols"])
        if packed_bytes != meta["packedBytes"]:
            raise AssertionError(f"{name}: packedBytes {packed_bytes} != {meta['packedBytes']}")
        if rebuilt != raw:
            raise AssertionError(f"{name}: EPB2 bytes differ (len {len(rebuilt)} vs {len(raw)})")
        print(f"Verified bit-exact EPB2 roundtrip on {name}: rows={meta['rows']} packedBytes={packed_bytes:,}")


def repack_chunks(zstd_level: int = 19) -> None:
    manifest_path = WORLD_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ref = json.loads(REF_MANIFEST.read_text(encoding="utf-8"))
    columns: list[str] = manifest["columns"]
    old_encs: list[dict] = manifest["encodings"]
    new_encs: list[dict] = [TARGET_ENCODINGS[col] for col in columns]

    tasks = [(WORLD_DIR / c["file"], columns, old_encs, new_encs, zstd_level) for c in manifest["chunks"]]
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(_repack_one_chunk, tasks))

    old_comp = sum(r["oldCompressed"] for r in results)
    new_comp = sum(r["compressedBytes"] for r in results)
    old_pack = sum(r["oldPacked"] for r in results)
    new_pack = sum(r["packedBytes"] for r in results)

    manifest["encodings"] = new_encs
    for chunk_meta, res in zip(manifest["chunks"], results, strict=True):
        chunk_meta["compressedBytes"] = res["compressedBytes"]
        chunk_meta["packedBytes"] = res["packedBytes"]
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    for ref_chunk, res in zip(ref["chunks"], results, strict=True):
        ref_chunk["compressedSha256"] = res["compressedSha256"]
        ref_chunk["packedSha256"] = res["packedSha256"]
    REF_MANIFEST.write_text(json.dumps(ref, indent=2) + "\n", encoding="utf-8")

    print(
        f"EPB2 chunks repacked: compressed {old_comp / 1048576:.2f} -> {new_comp / 1048576:.2f} MiB "
        f"({100 * new_comp / old_comp:.1f}%), GPU packedBytes {old_pack / 1048576:.2f} -> {new_pack / 1048576:.2f} MiB "
        f"({100 * new_pack / old_pack:.1f}%)"
    )


def _decode_avif_gray10(avif_bytes: bytes, width: int, height: int) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".avif") as tmp:
        tmp.write(avif_bytes)
        tmp.flush()
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", tmp.name, "-f", "rawvideo", "-pix_fmt", "gray10le", "pipe:1"],
            capture_output=True,
            check=True,
        )
    return np.frombuffer(proc.stdout, dtype="<u2").reshape(height, width)


def repack_terrains(quality: int = 84, speed: int = 4) -> None:
    for body in ("earth", "moon", "mars"):
        path = TEXTURES_DIR / f"{body}-terrain.bin"
        raw = path.read_bytes()
        magic = struct.unpack_from(">I", raw, 0)[0]
        if magic == ECT3_MAGIC:
            print(f"{path.name}: already ECT3 ({len(raw) / 1048576:.2f} MiB), skipping")
            continue
        if magic != ECT2_MAGIC:
            raise ValueError(f"{path.name}: expected ECT2, got {magic:#x}")
        codes, coast, polar_smoothed = decode_ect2(raw)
        ect3 = encode_ect3(codes, coast_u8=coast, polar_smoothed=polar_smoothed, quality=quality, speed=speed)
        path.write_bytes(ect3)

        # Verify elevation accuracy & bit-exact coast roundtrip
        width, height, flags, min_e, max_e, avif_len, _coast_len = struct.unpack_from("<IIIffII", ect3, 4)
        samples = _decode_avif_gray10(ect3[32 : 32 + avif_len], width, height)
        span = max(max_e - min_e, 1.0)
        reconstructed = min_e + samples.astype(np.float32) * (span / 1023.0)
        orig_elev = codes.astype(np.float32) - 32768.0
        err = reconstructed - orig_elev
        rmse = float(np.sqrt(np.mean(err * err)))
        max_abs = float(np.max(np.abs(err)))
        if coast is not None:
            rt_coast = load_earth_coast(path)
            expected_coast = (coast.astype(np.float32) - 128.0) / 4.0
            if not np.array_equal(rt_coast, expected_coast):
                raise AssertionError(f"{path.name}: coast channel roundtrip mismatch!")
        print(
            f"{path.name}: ECT2 {len(raw) / 1048576:.2f} -> ECT3 {len(ect3) / 1048576:.2f} MiB "
            f"(q={quality}, s={speed}, RMSE={rmse:.1f} m, max={max_abs:.1f} m, flags={flags})"
        )


def repack_textures(speed: int = 4) -> None:
    specs = [
        ("nasa-deep-star-map.webp", "nasa-deep-star-map.avif", 62),
        ("moon-albedo.webp", "moon-albedo.avif", 65),
        ("mars-albedo.webp", "mars-albedo.avif", 65),
    ]
    for src_name, dst_name, quality in specs:
        src = TEXTURES_DIR / src_name
        dst = TEXTURES_DIR / dst_name
        if not src.exists():
            raise FileNotFoundError(f"Missing source texture {src}")
        with tempfile.TemporaryDirectory() as td:
            tmp_png = Path(td) / "src.png"
            with Image.open(src) as im:
                im.convert("RGB").save(tmp_png)
            subprocess.run(
                ["avifenc", "-c", "aom", "-q", str(quality), "-s", str(speed), "-j", "all", str(tmp_png), str(dst)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        print(
            f"{src_name} ({src.stat().st_size / 1048576:.2f} MiB) -> "
            f"{dst_name} ({dst.stat().st_size / 1048576:.2f} MiB, q={quality}, s={speed})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Verify bit-exact EPB2 roundtrip without modifying")
    parser.add_argument("--terrains", action="store_true", help="Convert base terrains ECT2 -> ECT3")
    parser.add_argument("--textures", action="store_true", help="Convert base textures WebP -> AVIF")
    parser.add_argument("--chunks", action="store_true", help="Re-quantize all 36 Earth Score EPB2 chunks")
    parser.add_argument("--all", action="store_true", help="Run terrains, textures, and chunks")
    parser.add_argument("--terrain-quality", type=int, default=84)
    parser.add_argument("--avif-speed", type=int, default=4)
    parser.add_argument("--zstd-level", type=int, default=19)
    args = parser.parse_args()

    if args.verify_only:
        verify_epb2_roundtrip()
        return

    do_terrains = args.all or args.terrains
    do_textures = args.all or args.textures
    do_chunks = args.all or args.chunks
    if not (do_terrains or do_textures or do_chunks):
        parser.error("Specify --verify-only, --terrains, --textures, --chunks, or --all")

    if do_chunks:
        verify_epb2_roundtrip()
        repack_chunks(zstd_level=args.zstd_level)
    if do_terrains:
        repack_terrains(quality=args.terrain_quality, speed=args.avif_speed)
    if do_textures:
        repack_textures(speed=args.avif_speed)


if __name__ == "__main__":
    main()
