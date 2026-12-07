# Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
# SPDX-License-Identifier: BSD-3-Clause
"""Golden test for the integer log-mel front end (``sketches/common/crest_logmel.h``).

Clips (int16 PCM at 16 kHz) are built on the host:

- synthetic: silence, 1 kHz sine at -6 dBFS, 50 Hz-7.95 kHz chirp at
  -12 dBFS, white noise at -20 dBFS, and a quiet clip (440 Hz sine at
  -50 dBFS plus noise at -60 dBFS);
- optional real clips from ``--wav``, loaded by the reference front end's own
  code (see below) and centre-cropped or zero-padded to the clip length.

Every clip is quantized to int16 first, and the reference sees exactly those
samples (``pcm / 32768``), so the comparison isolates the front end.

Two front ends (``--frontend``):

- ``nas_v1`` (default): embedded-systme-project ``nas/data.py`` on the
  ``crest_integration`` branch, imported from ``--nas-repo`` (a checkout or
  ``git archive`` of that branch, not copied): ``crops`` (eval centre crop)
  for real clips, ``extract`` for the log-mel (librosa ``center=True``,
  constant padding, 101 frames per 1 s), then the per-mel z-score with the
  feature cache's ``--manifest`` mean / std. The C build uses the default
  ``crest_logmel.h`` with a ``crest_logmel_norm.h`` generated from the same
  manifest and the model's input quantization (``--model``, or
  ``--input-scale`` / ``--input-zero-point``).
- ``legacy``: the old ``training.features.log_mel`` from ``--training-repo``
  with ``configs/baseline.yaml`` (98 frames per 1 s, no normalization, the
  DSCNN_64_SC input quantization); the C build uses ``CREST_LOGMEL_LEGACY=1``.

The int8 reference is ``np.clip(np.rint(x / scale) + zero_point, -128, 127)``
as in ``quantization/validate_int8.py``, with ``x`` the normalized (nas_v1) or
raw (legacy) float32 log-mel.

Candidates:

- ``host-q15`` / ``host-q31``: ``crest_logmel.h`` compiled with g++ here;
- ``board``: a dump from ``sketches/logmel_golden`` (``--board-dump``).

Reported per clip and overall: max and mean absolute error of the float
log-mel, and the fraction of int8 values that differ (plus the largest int8
difference).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
COMMON_DIR = REPO_ROOT / "sketches" / "common"
TFLM_SRC = REPO_ROOT / "tools" / "arduino-user" / "libraries" / "Arduino_TensorFlowLite" / "src"
DEFAULT_TRAINING_REPO = REPO_ROOT.parent / "embedded-systme-project"
DEFAULT_BUILD_DIR = SCRIPT_DIR / "build"
DEFAULT_RESULTS_DIR = SCRIPT_DIR / "results"
SAMPLE_RATE = 16000
# Legacy front end: input quantization shared by all DSCNN_64_SC int8 exports (1s and 2s).
INPUT_SCALE = 0.07683266699314117
INPUT_ZERO_POINT = 52
NORM_HEADER = "crest_logmel_norm.h"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import export_logmel_norm_tables as norm_tables  # noqa: E402
from export_logmel_tables import MEL_COUNTS, N_MELS  # noqa: E402


@dataclass
class Frontend:
    """Which front end to test and its parameters."""

    mode: str = "legacy"  # "nas_v1" or "legacy"
    training_repo: Path = DEFAULT_TRAINING_REPO
    nas_repo: Path = DEFAULT_TRAINING_REPO
    mean: Optional[np.ndarray] = None
    std: Optional[np.ndarray] = None
    input_scale: float = INPUT_SCALE
    input_zero_point: int = INPUT_ZERO_POINT
    source: Optional[Dict[str, Optional[str]]] = None
    mels: int = N_MELS  # 64 or 128 (CREST_LOGMEL_MELS); legacy is 64 only

    @property
    def legacy(self) -> bool:
        """True for the old front end."""
        return self.mode == "legacy"

    def norm_header(self) -> str:
        """Text of ``crest_logmel_norm.h`` for this front end (nas_v1 only)."""
        return norm_tables.render(self.mean, self.std, self.input_scale, self.input_zero_point, self.source or {})


def _import_nas(nas_repo: Path):
    """``nas.data`` from a crest_integration checkout."""
    if not (nas_repo / "nas" / "data.py").exists():
        raise FileNotFoundError(f"{nas_repo}/nas/data.py not found (pass --nas-repo)")
    if str(nas_repo) not in sys.path:
        sys.path.insert(0, str(nas_repo))
    from nas import data as nas_data

    return nas_data


CHIRALE_SRC = TFLM_SRC
# kissfft files to vendor for boards without Chirale, with their includes
# rewritten from "third_party/kissfft/..." to file-relative paths.
KISSFFT_VENDOR = {
    "kiss_fft.c": ("third_party/kissfft/kiss_fft.c", {"third_party/kissfft/_kiss_fft_guts.h": "_kiss_fft_guts.h"}),
    "_kiss_fft_guts.h": ("third_party/kissfft/_kiss_fft_guts.h", {"third_party/kissfft/kiss_fft.h": "kiss_fft.h"}),
    "kiss_fft.h": ("third_party/kissfft/kiss_fft.h", {}),
    "tools/kiss_fftr.c": ("third_party/kissfft/tools/kiss_fftr.c", {
        "third_party/kissfft/tools/kiss_fftr.h": "kiss_fftr.h",
        "third_party/kissfft/_kiss_fft_guts.h": "../_kiss_fft_guts.h",
    }),
    "tools/kiss_fftr.h": ("third_party/kissfft/tools/kiss_fftr.h", {"third_party/kissfft/kiss_fft.h": "../kiss_fft.h"}),
    "kiss_fft_common.h": ("tensorflow/lite/experimental/microfrontend/lib/kiss_fft_common.h", {}),
    "COPYING": ("third_party/kissfft/COPYING", {}),
}


def vendor_kissfft(common_dir: Path, source_root: Path = CHIRALE_SRC) -> Path:
    """Copy kissfft from the Chirale submodule into ``common_dir/kissfft``.

    Includes are rewritten to file-relative paths so the copies are used even
    when the board's core ships its own (different) kissfft headers.

    Returns
    -------
    Path
        The ``kissfft`` directory.
    """
    target = common_dir / "kissfft"
    for name, (relative, replacements) in KISSFFT_VENDOR.items():
        text = (source_root / relative).read_text(encoding="utf-8")
        for old, new in replacements.items():
            if old not in text:
                raise ValueError(f"{relative}: expected include {old!r}")
            text = text.replace(old, new)
        if re.search(r'^\s*#\s*include\s*"third_party/kissfft', text, re.MULTILINE):
            raise ValueError(f"{relative}: unrewritten kissfft include")
        out = target / name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    return target


def inv_scale_q24(scale: float = INPUT_SCALE) -> int:
    """``round(2^24 / scale)`` as used by ``crest_logmel::quantize``."""
    return int(round((1 << 24) / scale))


def to_int16(waveform: np.ndarray) -> np.ndarray:
    """Quantize a float waveform in [-1, 1) to int16 PCM (round, clip)."""
    return np.clip(np.round(np.asarray(waveform, dtype=np.float64) * 32768.0), -32768, 32767).astype(np.int16)


def synthetic_clips(seconds: float, seed: int = 0) -> Dict[str, np.ndarray]:
    """Deterministic synthetic test clips as int16 PCM."""
    n = int(round(SAMPLE_RATE * seconds))
    t = np.arange(n) / SAMPLE_RATE
    rng = np.random.default_rng(seed)
    db = lambda level: 10 ** (level / 20)
    chirp = np.sin(2 * np.pi * (50 * t + (7950 - 50) / (2 * seconds) * t ** 2))
    return {
        "silence": np.zeros(n, dtype=np.int16),
        "sine_1k_-6dB": to_int16(db(-6) * np.sin(2 * np.pi * 1000 * t)),
        "chirp_-12dB": to_int16(db(-12) * chirp),
        "noise_-20dB": to_int16(np.clip(db(-20) * rng.standard_normal(n), -1, 1)),
        "quiet_-50dB": to_int16(db(-50) * np.sin(2 * np.pi * 440 * t) + db(-60) * rng.standard_normal(n)),
    }


def wav_clip(path: Path, seconds: float, frontend: Frontend) -> np.ndarray:
    """Load a real clip with the reference front end's code, centre crop/pad, quantize to int16."""
    length = int(round(SAMPLE_RATE * seconds))
    if frontend.legacy:
        sys.path.insert(0, str(frontend.training_repo))
        from training.augment import crop_or_pad
        from training.dataset import read_waveform

        return to_int16(crop_or_pad(read_waveform(str(path), SAMPLE_RATE), length))
    nas = _import_nas(frontend.nas_repo)
    # crops(train=False) yields the eval centre crop (symmetric zero pad for short clips).
    # Hosts from 6cba574 take the crop length (``samples``); older ones crop 1 s only.
    if length != SAMPLE_RATE:
        import inspect

        if "samples" not in inspect.signature(nas.crops).parameters:
            raise ValueError("this nas/data.py crops 1 s only (no samples= argument)")
        return to_int16(next(nas.crops(path, path.name, False, samples=length)))
    return to_int16(next(nas.crops(path, path.name, False)))


def reference(pcm: np.ndarray, frontend: Frontend) -> np.ndarray:
    """Reference float32 log-mel ``(frames, mels)`` for int16 PCM (as ``pcm / 32768``), before normalization."""
    waveform = (pcm.astype(np.float32) / np.float32(32768.0)).astype(np.float32)
    if frontend.legacy:
        sys.path.insert(0, str(frontend.training_repo))
        from training.features import log_mel

        audio = yaml.safe_load((frontend.training_repo / "configs" / "baseline.yaml").read_text())["audio"]
        return log_mel(waveform, audio)[..., 0]
    return _import_nas(frontend.nas_repo).extract(waveform, frontend.mels)


def reference_int8(log_mel: np.ndarray, frontend: Frontend) -> np.ndarray:
    """int8 input exactly as the pipeline computes it (``quantization/validate_int8.py``)."""
    if frontend.legacy:
        value = log_mel.astype(np.float32)
        return np.clip(np.rint(value / INPUT_SCALE) + INPUT_ZERO_POINT, -128, 127).astype(np.int8)
    return norm_tables.reference_int8(log_mel, frontend.mean, frontend.std, frontend.input_scale,
                                      frontend.input_zero_point)


def build_host(bits: int, build_dir: Path, frontend: Frontend, vendored: bool = False) -> Path:
    """Compile the host harness for a FFT width and front end; return the binary path.

    ``vendored`` builds like a board without Chirale (ESP32): a copy of
    ``sketches/common`` with ``vendor_kissfft`` applied and no TFLM include
    path, so only the vendored kissfft sources can be used. The nas_v1 build
    gets its ``crest_logmel_norm.h`` from ``build_dir/norm``.
    """
    build_dir.mkdir(parents=True, exist_ok=True)
    tag = "legacy" if frontend.legacy else "nas_v1"
    binary = build_dir / f"host_logmel_q{bits - 1}_{tag}_{frontend.mels}{'_vendored' if vendored else ''}"
    sources = [str(SCRIPT_DIR / "host_logmel.cpp")]
    extra = [f"-DCREST_LOGMEL_LEGACY={int(frontend.legacy)}", f"-DCREST_LOGMEL_MELS={frontend.mels}"]
    includes = []
    if not frontend.legacy:
        norm_dir = build_dir / "norm"
        norm_dir.mkdir(exist_ok=True)
        (norm_dir / NORM_HEADER).write_text(frontend.norm_header(), encoding="utf-8")
        includes.append(f"-I{norm_dir}")
    if vendored:
        if bits != 32:
            raise ValueError("vendored kissfft supports q31 only")
        common = build_dir / "vendored_common"
        if common.exists():
            shutil.rmtree(common)
        shutil.copytree(COMMON_DIR, common)
        vendor_kissfft(common)
        includes.insert(0, f"-I{common}")
        extra.append("-DCREST_LOGMEL_VENDORED_KISSFFT=1")
    else:
        includes = [f"-I{COMMON_DIR}", f"-I{TFLM_SRC}", *includes]
        if bits == 16:
            sources.append(str(TFLM_SRC / "tensorflow" / "lite" / "experimental" / "microfrontend" / "lib" / "kiss_fft_int16.cpp"))
    cmd = ["g++", "-O2", "-std=c++17", f"-DCREST_LOGMEL_FFT_BITS={bits}", *extra, *includes,
           *sources, "-o", str(binary)]
    subprocess.run(cmd, check=True)
    return binary


def run_host(binary: Path, pcm: np.ndarray) -> Dict[str, np.ndarray]:
    """Run the host harness on one clip."""
    with tempfile.TemporaryDirectory() as tmp:
        pcm_path, out_path = Path(tmp) / "in.pcm", Path(tmp) / "out.bin"
        pcm.astype("<i2").tofile(pcm_path)
        subprocess.run([str(binary), str(pcm_path), str(out_path), str(inv_scale_q24()), str(INPUT_ZERO_POINT)],
                       check=True)
        raw = out_path.read_bytes()
    frames, mels = (int(v) for v in np.frombuffer(raw[:8], "<i4"))
    count = frames * mels
    ln = np.frombuffer(raw[8:8 + 4 * count], "<i4").reshape(frames, mels)
    q = np.frombuffer(raw[8 + 4 * count:8 + 5 * count], np.int8).reshape(frames, mels)
    return {"ln_q16": ln.copy(), "int8": q.copy()}


def parse_board_dump(path: Path) -> Dict[str, Dict[str, np.ndarray]]:
    """Parse ``LM``/``Q8`` lines from the golden sketch's serial output."""
    ln: Dict[str, Dict[int, List[int]]] = {}
    q8: Dict[str, Dict[int, List[int]]] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.strip().split()
        if len(parts) == 4 and parts[0] == "LM":
            words = bytes.fromhex(parts[3])
            ln.setdefault(parts[1], {})[int(parts[2])] = np.frombuffer(words, "<i4").tolist()
        elif len(parts) == 4 and parts[0] == "Q8":
            q8.setdefault(parts[1], {})[int(parts[2])] = np.frombuffer(bytes.fromhex(parts[3]), np.int8).tolist()
    out = {}
    for clip, frames in ln.items():
        order = sorted(frames)
        out[clip] = {
            "ln_q16": np.array([frames[f] for f in order], dtype=np.int32),
            "int8": np.array([q8[clip][f] for f in order], dtype=np.int8),
        }
    return out


def compare(ref: np.ndarray, ref_q: np.ndarray, cand: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Error statistics of a candidate against the reference."""
    if cand["ln_q16"].shape != ref.shape:
        return {"error": f"shape {cand['ln_q16'].shape} != {ref.shape}"}
    ln = cand["ln_q16"].astype(np.float64) / 65536.0
    abs_err = np.abs(ln - ref.astype(np.float64))
    q_diff = np.abs(cand["int8"].astype(np.int32) - ref_q.astype(np.int32))
    return {
        "max_abs_err": float(abs_err.max()),
        "mean_abs_err": float(abs_err.mean()),
        "int8_diff_fraction": float((q_diff > 0).mean()),
        "int8_max_diff": int(q_diff.max()),
        "values": int(ref.size),
        "frames": int(ref.shape[0]),
    }


def write_clip_header(path: Path, clips: Dict[str, np.ndarray]) -> None:
    """Write the clips as a C header for the golden sketch."""
    lines = [
        "// GENERATED by analysis_scripts/rp2040_logmel/golden_logmel.py; do not edit.",
        "#pragma once",
        "#include <stdint.h>",
        f"#define GOLDEN_NUM_CLIPS {len(clips)}",
    ]
    names = list(clips)
    for i, name in enumerate(names):
        values = ",".join(str(int(v)) for v in clips[name])
        lines.append(f"static const int16_t kGoldenClip{i}[{len(clips[name])}] = {{{values}}};")
    lines.append("static const int16_t* const kGoldenClips[] = {" + ",".join(f"kGoldenClip{i}" for i in range(len(names))) + "};")
    lines.append("static const int32_t kGoldenClipLength[] = {" + ",".join(str(len(clips[n])) for n in names) + "};")
    lines.append("static const char* const kGoldenClipName[] = {" + ",".join(f'"{n}"' for n in names) + "};")
    lines.append(f"#define GOLDEN_INV_SCALE_Q24 {inv_scale_q24()}")
    lines.append(f"#define GOLDEN_ZERO_POINT {INPUT_ZERO_POINT}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize(per_clip: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """Combine per-clip statistics (weighted by value count)."""
    values = sum(s["values"] for s in per_clip.values())
    return {
        "max_abs_err": max(s["max_abs_err"] for s in per_clip.values()),
        "mean_abs_err": sum(s["mean_abs_err"] * s["values"] for s in per_clip.values()) / values,
        "int8_diff_fraction": sum(s["int8_diff_fraction"] * s["values"] for s in per_clip.values()) / values,
        "int8_max_diff": max(s["int8_max_diff"] for s in per_clip.values()),
        "values": values,
        "frames_per_clip": sorted({s["frames"] for s in per_clip.values()}),
    }


def add_frontend_args(parser: argparse.ArgumentParser) -> None:
    """Front-end selection flags shared with ``run_logmel_golden_board.py``."""
    parser.add_argument("--frontend", choices=("nas_v1", "legacy"), default="nas_v1")
    parser.add_argument("--training-repo", type=Path, default=DEFAULT_TRAINING_REPO,
                        help="Old training repo (legacy front end).")
    parser.add_argument("--nas-repo", type=Path, default=DEFAULT_TRAINING_REPO,
                        help="Checkout of the crest_integration branch, containing nas/ (nas_v1).")
    parser.add_argument("--manifest", type=Path, default=None, help="Feature-cache manifest.json (nas_v1).")
    parser.add_argument("--model", type=Path, default=None, help="int8 .tflite for the input quantization (nas_v1).")
    parser.add_argument("--input-scale", type=float, default=None)
    parser.add_argument("--input-zero-point", type=int, default=None)
    parser.add_argument("--mels", type=int, choices=MEL_COUNTS, default=None,
                        help="Mel bins (default: the manifest's; legacy 64).")


def frontend_from_args(args: argparse.Namespace) -> Frontend:
    """Build the :class:`Frontend` from the parsed flags."""
    if args.frontend == "legacy":
        if args.mels not in (None, N_MELS):
            raise SystemExit("the legacy front end is 64-mel only")
        return Frontend(mode="legacy", training_repo=args.training_repo)
    if args.manifest is None:
        raise SystemExit("--frontend nas_v1 needs --manifest")
    mean, std = norm_tables.load_stats(args.manifest)
    mels = args.mels or len(mean)
    if len(mean) != mels or mels not in MEL_COUNTS:
        raise SystemExit(f"{args.manifest}: {len(mean)} mel bins; --mels {mels}; front-end tables exist for {MEL_COUNTS}")
    if args.model is not None:
        scale, zero_point = norm_tables.model_input_quantization(args.model)
    elif args.input_scale is not None and args.input_zero_point is not None:
        scale, zero_point = args.input_scale, args.input_zero_point
    else:
        raise SystemExit("--frontend nas_v1 needs --model, or --input-scale and --input-zero-point")
    source = {"manifest": str(args.manifest), "model": str(args.model) if args.model else None}
    return Frontend(mode="nas_v1", training_repo=args.training_repo, nas_repo=args.nas_repo, mean=mean, std=std,
                    input_scale=scale, input_zero_point=zero_point, source=source, mels=mels)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_frontend_args(parser)
    parser.add_argument("--seconds", type=float, default=1.0)
    parser.add_argument("--wav", type=Path, nargs="*", default=[], help="Real clips (e.g. UrbanSound8K .wav).")
    parser.add_argument("--bits", type=int, nargs="+", default=[16, 32], choices=[16, 32])
    parser.add_argument("--board-dump", type=Path, default=None, help="Serial output of sketches/logmel_golden.")
    parser.add_argument("--write-header", type=Path, default=None, help="Write the clips as a C header and exit.")
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    parser.add_argument("--json", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    """Run the golden comparison."""
    args = parse_args()
    frontend = frontend_from_args(args)
    clips = synthetic_clips(args.seconds)
    for wav in args.wav:
        clips[f"wav_{wav.stem}"] = wav_clip(wav, args.seconds, frontend)
    if args.write_header:
        write_clip_header(args.write_header, clips)
        print(f"wrote {args.write_header} ({len(clips)} clips)")
        return 0

    refs = {name: reference(pcm, frontend) for name, pcm in clips.items()}
    candidates: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    for bits in args.bits:
        binary = build_host(bits, args.build_dir, frontend)
        candidates[f"host-q{bits - 1}"] = {name: run_host(binary, pcm) for name, pcm in clips.items()}
    if args.board_dump is not None:
        candidates["board"] = parse_board_dump(args.board_dump)

    report: Dict[str, Dict[str, Dict[str, float]]] = {}
    for cand_name, outputs in candidates.items():
        per_clip = {}
        for clip, ref in refs.items():
            if clip not in outputs:
                continue
            per_clip[clip] = compare(ref, reference_int8(ref, frontend), outputs[clip])
        report[cand_name] = {"frontend": frontend.mode, "per_clip": per_clip, "overall": summarize(per_clip)}
        if "board" in candidates and cand_name == "board":
            # A clip missing on either side fails the check instead of being skipped.
            missing = sorted(set(refs) ^ set(outputs))
            report[cand_name]["missing_clips"] = missing
            for host_name in [c for c in candidates if c.startswith("host-")]:
                host = candidates[host_name]
                same = not missing and set(outputs) == set(host) and all(
                    np.array_equal(outputs[c]["ln_q16"], host[c]["ln_q16"])
                    and np.array_equal(outputs[c]["int8"], host[c]["int8"])
                    for c in outputs
                )
                report[cand_name][f"bit_exact_vs_{host_name}"] = same

    for cand_name, data in report.items():
        print(f"== {cand_name} (frontend {frontend.mode})")
        for clip, s in data["per_clip"].items():
            print(f"  {clip:18s} frames={s['frames']} max_abs_err={s['max_abs_err']:.5f} "
                  f"mean_abs_err={s['mean_abs_err']:.6f} int8_diff={s['int8_diff_fraction'] * 100:.3f}% "
                  f"int8_max_diff={s['int8_max_diff']}")
        o = data["overall"]
        print(f"  OVERALL            frames={o['frames_per_clip']} max_abs_err={o['max_abs_err']:.5f} "
              f"mean_abs_err={o['mean_abs_err']:.6f} int8_diff={o['int8_diff_fraction'] * 100:.3f}% "
              f"int8_max_diff={o['int8_max_diff']} (n={o['values']})")
        for key, value in data.items():
            if key.startswith("bit_exact") or key == "missing_clips":
                print(f"  {key}: {value}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
