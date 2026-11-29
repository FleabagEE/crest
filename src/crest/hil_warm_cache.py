# Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
# SPDX-License-Identifier: BSD-3-Clause
"""Warm the hardware worker's MCU build cache before a run.

The worker reuses one build directory per board across trials
(``crest.hil_backends.McuBackend``), so only the first trial after the cache is
created pays for a full build (RP2040 ~6 min). This command does that build
ahead of time, compile only, with the worker's settings:

- the same candidate directory (``--build-cache``);
- the same run counts (``--runs`` / ``--warmup``, the worker's defaults), which
  are compile flags and select the build path;
- for the ESP32-S3 both the internal-SRAM and the PSRAM-arena builds.

No board needs to be attached.

    python -m crest.hil_warm_cache --model trial_001_dummy.tflite
    python -m crest.hil_warm_cache --run-dir <shared run folder>   # its first dummy model

Run it with the same ``ARDUINO_CLI_BIN`` and build-cache settings as the worker.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

from crest import hil_backends as hb
from crest.hil_worker import DEFAULT_RUNS, DEFAULT_WARMUP

BOARDS = {"RP2040": "RP2040", "rp2040": "RP2040", "ESP32-S3": "ESP32-S3", "esp32s3": "ESP32-S3",
          "xiao_esp32s3": "ESP32-S3"}


def find_model(run_dir: Path) -> Path:
    """The first dummy model in a run folder."""
    models = sorted(Path(run_dir).glob("trial_*_dummy.tflite"))
    if not models:
        raise FileNotFoundError(f"no trial_*_dummy.tflite in {run_dir}; pass --model")
    return models[0]


def warm(model: Path, boards: List[str], runs: int = DEFAULT_RUNS, warmup: int = DEFAULT_WARMUP,
         build_cache: Path = hb.DEFAULT_BUILD_CACHE) -> List[Dict[str, object]]:
    """Compile ``model`` into each board's build cache; return one record per build."""
    results: List[Dict[str, object]] = []
    for board in boards:
        results += hb.McuBackend(BOARDS[board], build_cache=build_cache).warm(model, runs, warmup)
    return results


def main(argv: Optional[List[str]] = None) -> int:
    """Warm the cache; exit 1 if any build failed."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path, help="Any int8 .tflite the sketch can run (e.g. a sample dummy).")
    source.add_argument("--run-dir", type=Path, help="Use the first trial_*_dummy.tflite in this run folder.")
    parser.add_argument("--boards", nargs="+", choices=sorted(BOARDS), default=["RP2040", "ESP32-S3"])
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS, help="Must match the worker's --runs.")
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP, help="Must match the worker's --warmup.")
    parser.add_argument("--build-cache", type=Path, default=hb.DEFAULT_BUILD_CACHE)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
    model = args.model or find_model(args.run_dir)
    results = warm(model, args.boards, args.runs, args.warmup, args.build_cache)
    for record in results:
        sys.stdout.write(json.dumps(record) + "\n")
    sys.stdout.flush()
    return 0 if all(r["compiled"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
