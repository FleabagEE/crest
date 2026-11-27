# Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
# SPDX-License-Identifier: BSD-3-Clause
"""Generate ``crest_logmel_norm.h``: the per-mel normalization + int8 tables.

The NAS v1 front end (embedded-systme-project ``nas/data.py``) feeds the model
``(log_mel - mean[m]) / (std[m] + 1e-8)``, with ``mean`` / ``std`` from the
feature cache's ``manifest.json``, and the int8 input is
``clip(rint(x / scale) + zero_point)`` with the model's input quantization.
That is one affine map per mel bin before rounding::

    q = rint(ln * a[m] + b[m]),  a[m] = 1 / ((std[m] + 1e-8) * scale),
                                 b[m] = zero_point - mean[m] * a[m]

(the integer zero point can move inside ``rint``). The header stores
``a[m]`` in Q24 and ``b[m]`` in Q40 as int64, which ``crest_logmel::quantize``
applies to the Q16 log-mel. ``std[m] + 1e-8`` is computed in float32, as in
``nas/data.py``.

Input quantization comes from ``--model`` (the int8 ``.tflite``) or from
``--input-scale`` and ``--input-zero-point``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "sketches" / "common" / "crest_logmel_norm.h"
EPSILON = 1e-8
A_FRAC_BITS = 24
B_FRAC_BITS = 40
# |ln| in Q16 is below 2^21 (ln(1e-6) = -13.8), so ln * a_q24 stays far from
# int64 overflow while a < 2^17; larger slopes mean a degenerate std.
MAX_SLOPE = float(1 << 17)


def load_stats(manifest: Path) -> Tuple[np.ndarray, np.ndarray]:
    """``mean`` and ``std`` (float32) from a manifest (or any JSON with both keys)."""
    data = json.loads(manifest.read_text(encoding="utf-8"))
    mean = np.asarray(data["mean"], dtype=np.float32)
    std = np.asarray(data["std"], dtype=np.float32)
    if mean.ndim != 1 or mean.shape != std.shape:
        raise ValueError(f"mean {mean.shape} and std {std.shape} must be equal-length vectors")
    if not (np.isfinite(mean).all() and np.isfinite(std).all()) or (std < 0).any():
        raise ValueError("invalid normalization stats")
    return mean, std


def _tflite_schema():
    """TensorFlow's generated flatbuffer schema, loaded by path.

    Importing it through the ``tensorflow`` package would initialize the TF
    runtime, which loads the system libstdc++ on some hosts and then breaks a
    later scipy import (CXXABI_1.3.15). The schema module only needs
    ``flatbuffers``.
    """
    import importlib.util

    spec = importlib.util.find_spec("tensorflow")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("tensorflow is needed for its .tflite schema")
    path = Path(list(spec.submodule_search_locations)[0]) / "lite" / "python" / "schema_py_generated.py"
    module_spec = importlib.util.spec_from_file_location("crest_tflite_schema", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def model_input_quantization(model: Path) -> Tuple[float, int]:
    """Input ``(scale, zero_point)`` of an int8 ``.tflite``, read from the flatbuffer."""
    schema = _tflite_schema()
    m = schema.Model.GetRootAsModel(model.read_bytes(), 0)
    graph = m.Subgraphs(0)
    tensor = graph.Tensors(graph.Inputs(0))
    q = tensor.Quantization()
    if tensor.Type() != schema.TensorType.INT8 or q is None or q.ScaleLength() != 1:
        raise ValueError(f"{model}: input is not per-tensor int8-quantized")
    scale, zero_point = float(q.Scale(0)), int(q.ZeroPoint(0))
    if not scale > 0:
        raise ValueError(f"{model}: invalid input scale {scale}")
    return scale, zero_point


def affine(mean: np.ndarray, std: np.ndarray, scale: float, zero_point: int) -> Tuple[np.ndarray, np.ndarray]:
    """Exact per-mel slope and offset (float64) of the normalized int8 map."""
    denom = (np.asarray(std, np.float32) + np.float32(EPSILON)).astype(np.float64)
    if (denom <= 0).any():
        raise ValueError("std + 1e-8 must be positive")
    a = 1.0 / (denom * float(scale))
    b = float(zero_point) - np.asarray(mean, np.float32).astype(np.float64) * a
    if np.abs(a).max() >= MAX_SLOPE:
        raise ValueError(f"slope {np.abs(a).max():.3g} too large (std too small for the int64 fold)")
    return a, b


def fixed_point(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``a`` in Q24 and ``b`` in Q40, as int64."""
    return (np.round(a * (1 << A_FRAC_BITS)).astype(np.int64),
            np.round(b * float(1 << B_FRAC_BITS)).astype(np.int64))


def c_array(ctype: str, name: str, values: Sequence[int], suffix: str = "", per_line: int = 6) -> str:
    """Format a C array definition."""
    items = [f"{int(v)}{suffix}" for v in values]
    lines = [", ".join(items[i:i + per_line]) for i in range(0, len(items), per_line)]
    return f"static const {ctype} {name}[{len(items)}] = {{\n  " + ",\n  ".join(lines) + "\n};\n"


def render(mean: np.ndarray, std: np.ndarray, scale: float, zero_point: int, source: Dict[str, Optional[str]]) -> str:
    """Render the header text."""
    a_q24, b_q40 = fixed_point(*affine(mean, std, scale, zero_point))
    lines = [
        "// Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory",
        "// SPDX-License-Identifier: BSD-3-Clause",
        "// GENERATED by analysis_scripts/rp2040_logmel/export_logmel_norm_tables.py; do not edit.",
        "// int8 = clamp(rint(((ln - mean[m]) / (std[m] + 1e-8)) / scale) + zero_point)",
        "//      = clamp(rint(ln * a[m] + b[m])); a in Q24, b in Q40.",
    ]
    lines += [f"// {key}: {value}" for key, value in source.items() if value is not None]
    lines += [
        f"// input scale {scale!r}, zero point {zero_point}",
        "#pragma once",
        "#include <stdint.h>",
        "",
        f"#define CREST_LOGMEL_NORM_NUM_MELS {len(mean)}",
        f"#define CREST_LOGMEL_NORM_INPUT_ZERO_POINT {zero_point}",
        "",
        c_array("int64_t", "kCrestLogmelNormScaleQ24", a_q24, "LL"),
        c_array("int64_t", "kCrestLogmelNormBiasQ40", b_q40, "LL"),
    ]
    return "\n".join(lines)


def reference_int8(log_mel: np.ndarray, mean: np.ndarray, std: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
    """The NAS pipeline's int8 input for a float32 log-mel ``(frames, mels)``.

    ``nas/data.py`` normalizes in float32; ``quantization/validate_int8.py``
    then quantizes with ``np.clip(np.rint(value / scale) + zero, -128, 127)``.
    """
    x = np.asarray(log_mel, dtype=np.float32)
    normalized = (x - np.asarray(mean, np.float32)) / (np.asarray(std, np.float32) + np.float32(EPSILON))
    return np.clip(np.rint(normalized.astype(np.float32) / np.float32(scale)) + zero_point, -128, 127).astype(np.int8)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, required=True, help="Feature-cache manifest.json (mean, std).")
    parser.add_argument("--model", type=Path, default=None, help="int8 .tflite to read the input quantization from.")
    parser.add_argument("--input-scale", type=float, default=None)
    parser.add_argument("--input-zero-point", type=int, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> int:
    """Write the header."""
    args = parse_args()
    mean, std = load_stats(args.manifest)
    if args.model is not None:
        scale, zero_point = model_input_quantization(args.model)
    elif args.input_scale is not None and args.input_zero_point is not None:
        scale, zero_point = args.input_scale, args.input_zero_point
    else:
        raise SystemExit("give --model, or both --input-scale and --input-zero-point")
    source = {"manifest": args.manifest.name, "model": args.model.name if args.model else None}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(mean, std, scale, zero_point, source), encoding="utf-8")
    print(f"wrote {args.output} ({len(mean)} mels, scale {scale!r}, zero point {zero_point})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
