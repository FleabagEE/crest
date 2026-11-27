# Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
# SPDX-License-Identifier: BSD-3-Clause
"""Check the worker's MCU build cache: identical firmware, and how much compile time it saves.

For each board, compile-only (no board needed):

1. ``cold``: model B staged into an empty cache directory and compiled from
   scratch (what every trial did before the build cache).
2. ``prime``: model A staged into an empty cache directory through
   ``McuBackend._stage`` (the worker's code path) and compiled.
3. ``warm``: model B restaged into the same cache directory and compiled; only
   the sketch and ``model.cc`` should rebuild.

Then compares the flashable images of ``cold`` and ``warm`` byte for byte
(RP2040 ``.bin``/``.uf2``/``.hex``, ESP32-S3 ``.bin``) and prints the
compile times and the number of differing bytes per image. The RP2040 images
are identical. ESP-IDF images can never be: they embed the build time
(``__TIME__``), the ``app_elf_sha256`` of the ELF in the app descriptor
(image offsets 176-207) and an image checksum + SHA-256 at the end, so two
builds seconds apart differ in those ~67 bytes even when all code and data
are identical. Both builds use the latency bench's compile path with the same
flags, through ``run_rp2040_latency_bench.py --compile-only``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from crest import hil_backends as hb  # noqa: E402

IMAGES = {"rp2040": (".bin", ".uf2", ".hex"), "xiao_esp32s3": (".bin",)}


def compile_only(candidate: Path, board: str, arena_kb: int, runs: int, window: int, channels: int, out: Path) -> dict:
    """Compile through the bench; return wall time and the result summary."""
    started = time.monotonic()
    cmd = [sys.executable, str(hb.BENCH_SCRIPT), "--candidate-dir", str(candidate), "--board", board,
           "--window-size", str(window), "--num-channels", str(channels), "--arena-kb", str(arena_kb),
           "--runs", str(runs), "--compile-only", "--output", str(out)]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    wall = time.monotonic() - started
    text = out.read_text(encoding="utf-8") if out.exists() else proc.stdout[-2000:] + proc.stderr[-2000:]
    return {"wall_s": round(wall, 1), "ok": "status=compiled" in text}


def images(candidate: Path, board: str) -> dict:
    """Flashable images in the candidate's build directory, by name."""
    found = {}
    for suffix in IMAGES[board]:
        for path in sorted((candidate / ".arduino-build").glob(f"*/*{suffix}")):
            if path.name.endswith(".bootloader.bin") or path.name.endswith(".partitions.bin"):
                continue
            found[path.name.replace(candidate.name, "<sketch>")] = path.read_bytes()
    return found


def differing_bytes(a: bytes, b: bytes) -> int:
    """Bytes that differ (plus any length difference)."""
    return sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))


def main() -> int:
    """Run the cold / prime / warm builds per board and compare."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-a", type=Path, required=True, help="Model that primes the cache.")
    parser.add_argument("--model-b", type=Path, required=True, help="Model built cold and warm, then compared.")
    parser.add_argument("--window", type=int, required=True, help="Model B input frames.")
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--arena-kb", type=int, default=160)
    parser.add_argument("--runs", type=int, default=10, help="CREST_INFERENCE_RUNS, as the worker uses.")
    parser.add_argument("--boards", nargs="+", default=["rp2040", "xiao_esp32s3"])
    parser.add_argument("--keep", type=Path, default=None, help="Keep the build directories here.")
    args = parser.parse_args()
    root = Path(args.keep or tempfile.mkdtemp(prefix="crest_build_cache_check_"))
    report = {}
    for board in args.boards:
        platform = "RP2040" if board == "rp2040" else "ESP32-S3"
        stage = hb._load(hb.BENCH_DIR / "stage_tflite_candidate.py", "crest_stage_tflite_candidate")
        work = root / board
        shutil.rmtree(work, ignore_errors=True)
        (work / "trial").mkdir(parents=True)
        # Cold = an empty cache, so the sketch name (and the model ID compiled in) match the warm build.
        cold_backend = hb.McuBackend(platform, build_cache=work / "cold_cache")
        warm_backend = hb.McuBackend(platform, build_cache=work / "cache")

        def trial(model: Path, name: str) -> hb.Trial:
            d = work / name
            d.mkdir(exist_ok=True)
            return hb.Trial(platform, 1, "check", model, {}, d)

        cold_dir = cold_backend._stage(trial(args.model_b, "cold"), stage)
        cold = compile_only(cold_dir, board, args.arena_kb, args.runs, args.window, args.channels, work / "cold.txt")
        warm_backend._stage(trial(args.model_a, "prime"), stage)
        prime_dir = warm_backend.build_cache / board / hb.CANDIDATE_NAME
        a_window = json.loads((prime_dir / "candidate.json").read_text())["window"]
        prime = compile_only(prime_dir, board, args.arena_kb, args.runs, a_window, args.channels, work / "prime.txt")
        warm_dir = warm_backend._stage(trial(args.model_b, "warm"), stage)
        warm = compile_only(warm_dir, board, args.arena_kb, args.runs, args.window, args.channels, work / "warm.txt")
        cold_images, warm_images = images(cold_dir, board), images(warm_dir, board)
        diffs = {name: differing_bytes(data, warm_images.get(name, b"")) for name, data in cold_images.items()}
        report[board] = {
            "cold_s": cold["wall_s"], "prime_s": prime["wall_s"], "warm_s": warm["wall_s"],
            "all_compiled": cold["ok"] and prime["ok"] and warm["ok"],
            "image_bytes": {name: len(data) for name, data in cold_images.items()},
            "differing_bytes": diffs, "identical": bool(cold_images) and not any(diffs.values()),
        }
        print(board, json.dumps(report[board]), flush=True)
    # ESP-IDF images carry a build timestamp and hashes over it (see the docstring).
    ok = all(r["all_compiled"] and (r["identical"] or (board == "xiao_esp32s3" and
                                                       r["differing_bytes"].get("<sketch>.ino.bin", 10 ** 9) <= 80))
             for board, r in report.items())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
