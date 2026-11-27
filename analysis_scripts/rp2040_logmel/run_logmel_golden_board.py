# Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
# SPDX-License-Identifier: BSD-3-Clause
"""Build, flash and run ``sketches/logmel_golden`` on a Nano RP2040 Connect.

Stages the golden sketch with ``sketches/common`` and a generated
``golden_clips.h`` (the same clips ``golden_logmel.py`` uses) and, for the
default ``--frontend nas_v1``, ``common/crest_logmel_norm.h`` from
``--manifest`` and the model's input quantization; ``--frontend legacy``
compiles with ``CREST_LOGMEL_LEGACY=1``. Compiles it
with ``CREST_LOGMEL_FFT_BITS``, uploads it through the board's CREST device
(``--board rp2040`` or ``xiao_esp32s3``; timeout + retries), captures the serial output until ``DONE``, saves it to
``results/board_dump_q<bits-1>_<timestamp>.txt``, prints the ``TIMING`` lines
and the compile memory figures, then runs ``golden_logmel.py --board-dump``
on the capture.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List

import serial

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
for _path in (REPO_ROOT / "src", SCRIPT_DIR, REPO_ROOT / "analysis_scripts" / "rp2040_latency_bench"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from crest.microcontrollers import arduino_base  # noqa: E402
from crest.microcontrollers.arduino_nano_rp2040 import wait_for_serial_port  # noqa: E402
import golden_logmel  # noqa: E402

SKETCH_DIR = REPO_ROOT / "sketches" / "logmel_golden"
def stage(build_dir: Path, seconds: float, wavs: List[Path], frontend: "golden_logmel.Frontend",
          vendored: bool = False) -> Path:
    """Stage the golden sketch; return its directory."""
    target = build_dir / "logmel_golden"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    shutil.copyfile(SKETCH_DIR / "logmel_golden.ino", target / "logmel_golden.ino")
    shutil.copytree(REPO_ROOT / "sketches" / "common", target / "common")
    if vendored:
        golden_logmel.vendor_kissfft(target / "common")
    if not frontend.legacy:
        (target / "common" / golden_logmel.NORM_HEADER).write_text(frontend.norm_header(), encoding="utf-8")
    clips = golden_logmel.synthetic_clips(seconds)
    for wav in wavs:
        clips[f"wav_{wav.stem}"] = golden_logmel.wav_clip(wav, seconds, frontend)
    golden_logmel.write_clip_header(target / "golden_clips.h", clips)
    return target


def capture(port: str, timeout_s: float) -> List[str]:
    """Send START and read lines until DONE (or ERROR / timeout)."""
    lines: List[str] = []
    with serial.Serial(port, 115200, timeout=0.2) as dut:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            line = dut.readline().decode(errors="replace").strip()
            if line == "DUT READY":
                break
        dut.write(b"START\n")
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            line = dut.readline().decode(errors="replace").strip()
            if not line or line == "DUT READY":
                continue
            lines.append(line)
            if line == "DONE" or line.startswith("ERROR"):
                break
    return lines


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--bits", type=int, default=32, choices=[16, 32])
    parser.add_argument("--board", choices=("rp2040", "xiao_esp32s3"), default="rp2040")
    parser.add_argument("--seconds", type=float, default=1.0)
    parser.add_argument("--wav", type=Path, nargs="*", default=[])
    golden_logmel.add_frontend_args(parser)
    parser.add_argument("--timeout-s", type=float, default=300.0)
    parser.add_argument("--compile-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    """Stage, build, flash, capture and compare."""
    args = parse_args()
    from bench_boards import make_device

    esp32 = args.board == "xiao_esp32s3"
    if esp32 and args.bits != 32:
        raise SystemExit("xiao_esp32s3 supports --bits 32 only (vendored q31 kissfft).")
    frontend = golden_logmel.frontend_from_args(args)
    build_dir = golden_logmel.DEFAULT_BUILD_DIR / f"golden_{args.board}_q{args.bits - 1}_{frontend.mode}_{frontend.mels}"
    device = make_device(args.board, serial_port=args.port)
    sketch = stage(build_dir, args.seconds, args.wav, frontend, vendored=esp32)
    defines = {"CREST_LOGMEL_FFT_BITS": args.bits, "CREST_LOGMEL_LEGACY": int(frontend.legacy),
               "CREST_LOGMEL_MELS": frontend.mels}
    if esp32:
        defines["CREST_LOGMEL_VENDORED_KISSFFT"] = 1
    result = arduino_base.compile_sketch(sketch_path=sketch, fqbn=device.spec.fqbn, build_defines=defines,
                                         board_options=device._board_options)
    print(f"compile success={result.success} flash_bytes={result.flash_bytes} ram_bytes={result.ram_bytes}")
    if not result.success:
        print(result.log[-3000:])
        return 1
    if args.compile_only:
        return 0
    upload = device.upload(sketch_path=sketch, build_dir=result.build_dir, serial_port=args.port)
    if not upload.success:
        print(upload.log[-2000:])
        return 1
    wait_for_serial_port(args.port, 15)
    lines = capture(args.port, args.timeout_s)
    golden_logmel.DEFAULT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prefix = "" if args.board == "rp2040" else f"{args.board}_"
    tag = "" if frontend.legacy else ("nas_v1_" if frontend.mels == 64 else f"nas_v1_{frontend.mels}mel_")
    dump = golden_logmel.DEFAULT_RESULTS_DIR / f"{prefix}board_dump_{tag}q{args.bits - 1}_{datetime.now():%Y%m%d_%H%M%S}.txt"
    dump.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for line in lines:
        if line.startswith(("INFO", "TIMING", "ERROR", "DONE")):
            print(line)
    print(f"dump: {dump} ({len(lines)} lines)")
    cmd = [sys.executable, str(SCRIPT_DIR / "golden_logmel.py"), "--board-dump", str(dump), "--bits", str(args.bits),
           "--seconds", str(args.seconds), "--frontend", args.frontend, "--training-repo", str(args.training_repo),
           "--nas-repo", str(args.nas_repo), "--json", str(dump.with_suffix(".json"))]
    if args.manifest is not None:
        cmd += ["--manifest", str(args.manifest), "--mels", str(frontend.mels)]
    if args.model is not None:
        cmd += ["--model", str(args.model)]
    elif args.input_scale is not None:
        cmd += ["--input-scale", repr(args.input_scale), "--input-zero-point", str(args.input_zero_point)]
    if args.wav:
        # One --wav with all paths: argparse replaces the list on a repeated flag.
        cmd += ["--wav", *(str(wav) for wav in args.wav)]
    return subprocess.run(cmd, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
