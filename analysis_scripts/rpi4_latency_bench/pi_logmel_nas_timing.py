# Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
# SPDX-License-Identifier: BSD-3-Clause
"""Time the NAS v1 log-mel front end on the Pi (runs ON the Pi).

Imports ``nas/data.py`` from the course repo's ``crest_integration`` branch
(``--nas-dir``, a copy of its ``nas/`` package) and times, on a fixed 1 s
chirp:

- ``window_1s_us_*``: the whole model input for a 1 s window, as the MCUs
  time it in batch: ``nas.data.extract`` (librosa, ``center=True``, constant
  padding, 101 frames), then the per-mel z-score with the manifest's mean /
  std (``(x - mean) / (std + epsilon)``, float32), then int8 with the model's
  input scale / zero point (``clip(rint(x / scale) + zero_point)``);
- ``window_2s_us_*``: the same for a 2 s window (201 frames);
- ``window_0.5s_us_*``: the same for a 0.5 s window (51 frames; the L = 0.5 s study);
- ``frame_us_*``: the same librosa call for one frame (512 samples,
  ``center=False``: one 400-sample Hann frame inside the 512-point FFT) plus
  its normalization and quantization, i.e. the work for one 10 ms hop when
  streaming;
- ``check_b64``: the int8 input of the chirp, for comparison with the host.

BLAS/OpenMP threads are pinned to ``--threads`` before numpy is imported.
Needs numpy, librosa, soundfile and PyYAML (``nas/data.py`` imports them).
"""

import argparse
import os
import sys

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--nas-dir", required=True, help="Directory that contains the nas/ package.")
parser.add_argument("--manifest", required=True, help="Feature-cache manifest.json (mean, std, epsilon).")
parser.add_argument("--input-scale", type=float, required=True)
parser.add_argument("--input-zero-point", type=int, required=True)
parser.add_argument("--mel-bins", type=int, default=64)
parser.add_argument("--threads", type=int, default=1)
parser.add_argument("--frame-runs", type=int, default=500)
parser.add_argument("--window-runs", type=int, default=50)
parser.add_argument("--warmup", type=int, default=5)
args = parser.parse_args()
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[var] = str(args.threads)

import base64  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, args.nas_dir)
import librosa  # noqa: E402
from nas.data import extract  # noqa: E402


def time_call(fn, runs, warmup):
    """Median/min/p95 microseconds of ``fn()`` over ``runs`` calls after warm-up."""
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(runs):
        start = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - start) / 1000.0)
    samples.sort()
    return {"median": statistics.median(samples), "min": samples[0],
            "p95": samples[max(0, int(round(0.95 * len(samples))) - 1)], "n": len(samples)}


def chirp(seconds):
    """Deterministic test waveform, int16-quantized like the golden clips."""
    n = int(16000 * seconds)
    t = np.arange(n) / 16000
    x = 10 ** (-12 / 20) * np.sin(2 * np.pi * (50 * t + (7950 - 50) / (2 * seconds) * t ** 2))
    return np.clip(np.round(x * 32768), -32768, 32767).astype(np.int16).astype(np.float32) / np.float32(32768.0)


def main():
    """Run the timings and print key=value lines."""
    manifest = json.load(open(args.manifest, encoding="utf-8"))
    mean = np.asarray(manifest["mean"], np.float32)
    std = np.asarray(manifest["std"], np.float32)
    eps = np.float32(manifest.get("epsilon", manifest.get("frontend", {}).get("epsilon", 1e-8)))
    scale, zero = np.float32(args.input_scale), args.input_zero_point

    def to_int8(log_mel):
        x = (log_mel - mean) / (std + eps)
        return np.clip(np.rint(x.astype(np.float32) / scale) + zero, -128, 127).astype(np.int8)

    def frame_log_mel(samples):
        power = librosa.feature.melspectrogram(
            y=samples, sr=16000, n_fft=512, hop_length=160, win_length=400, window="hann", n_mels=args.mel_bins,
            center=False, power=2.0, fmin=0, fmax=8000, htk=False, norm="slaney")
        return np.log(np.maximum(power, 1e-6)).T.astype(np.float32)

    w1, w2, w05 = chirp(1.0), chirp(2.0), chirp(0.5)
    frame = w1[:512].copy()
    assert extract(w1, args.mel_bins).shape == (101, args.mel_bins)
    assert extract(w05, args.mel_bins).shape == (51, args.mel_bins)
    assert frame_log_mel(frame).shape == (1, args.mel_bins)
    results = {
        "frame_us": time_call(lambda: to_int8(frame_log_mel(frame)), args.frame_runs, args.warmup),
        "window_1s_us": time_call(lambda: to_int8(extract(w1, args.mel_bins)), args.window_runs, args.warmup),
        "window_2s_us": time_call(lambda: to_int8(extract(w2, args.mel_bins)), args.window_runs, args.warmup),
        "window_0.5s_us": time_call(lambda: to_int8(extract(w05, args.mel_bins)), args.window_runs, args.warmup),
    }
    print(f"threads={args.threads} numpy={np.__version__} librosa={librosa.__version__} "
          f"python={sys.version.split()[0]}", flush=True)
    for name, stats in results.items():
        print(" ".join(f"{name}_{k}={v:.1f}" if k != "n" else f"{name}_n={v}" for k, v in stats.items()), flush=True)
    check = to_int8(extract(w1, args.mel_bins))
    print(f"check_shape={check.shape[0]}x{check.shape[1]}", flush=True)
    print("check_b64=" + base64.b64encode(check.tobytes()).decode("ascii"), flush=True)


if __name__ == "__main__":
    main()
