<!--
Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
SPDX-License-Identifier: BSD-3-Clause
-->

# RP2040 Log-Mel Front End

Integer-only log-mel for the Nano RP2040 Connect (Cortex-M0+, no FPU),
matching the course-project training front end
(`embedded-systme-project/training/features.py`, `log_mel`): 16 kHz, frame
400 / hop 160, periodic Hann, 512-point real FFT power spectrum, 64 Slaney mel
bins (`librosa.filters.mel(..., htk=False, norm='slaney')`),
`ln(max(mel, 1e-6))`, then int8 with `rint` like `quantization/validate_int8.py`.

## Two front ends

- **NAS v1 (default):** embedded-systme-project `nas/data.py` on the
  `crest_integration` branch. librosa `center=True` with
  `pad_mode="constant"`: the window is zero-padded by 200 samples (half a
  frame) on each side, so 1 s gives 101 frames (1 + n / 160). The int8 input
  is the per-mel z-score `(ln - mean[m]) / (std[m] + 1e-8)` with the feature
  cache's `manifest.json` statistics, quantized with the model's input scale
  and zero point. The normalization and quantization are one affine map per mel
  bin, folded into `crest_logmel::quantize(ln_q16, mel)` through
  `crest_logmel_norm.h`, which
  [`export_logmel_norm_tables.py`](export_logmel_norm_tables.py) generates per
  model (`--manifest`, and `--model` or `--input-scale` / `--input-zero-point`).
- **Legacy (`-DCREST_LOGMEL_LEGACY=1`):** the old `training/features.py`
  `log_mel`: no centering (98 frames per 1 s), no normalization, one global
  scale and zero point. Bit-exact with the code before the NAS v1 change.

Padding with zeros and framing as before equals librosa's centered STFT
exactly: the 400-sample Hann sits at offsets 56-455 of librosa's 512-sample
frame, so frame t covers samples [160t - 200, 160t + 200) either way, and the
FFT offset only changes the phase. (Checked in float64 on the 10 golden clips:
worst log difference 7e-13, 64 and 128 mels.)

**Hardware requirement:** none for the host scripts; a Nano RP2040 Connect or
XIAO ESP32-S3 for `run_logmel_golden_board.py`.

- [`export_logmel_tables.py`](export_logmel_tables.py) regenerates
  [`../../sketches/common/crest_logmel_tables.h`](../../sketches/common/crest_logmel_tables.h)
  (Hann Q16, sparse uint16 mel matrix, log2 LUT) with librosa 0.11.0 / numpy
  1.26.4, the versions pinned by the training repo.
- [`../../sketches/common/crest_logmel.h`](../../sketches/common/crest_logmel.h)
  is the header-only front end. It uses a kissfft fixed-point real FFT,
  `CREST_LOGMEL_FFT_BITS` 32 (q31, default for the golden sketch) or 16 (q15).
- [`golden_logmel.py`](golden_logmel.py) compares the host build (g++) and,
  with `--board-dump`, the board against the reference front end
  (`--frontend nas_v1`: `nas.data.crops` / `extract` from `--nas-repo` plus
  the `--manifest` normalization; `--frontend legacy`: the training code's
  `log_mel`). It reports frames per clip, max/mean absolute log-mel error and
  the fraction of int8 values that differ. Add real clips with `--wav`.
- [`run_logmel_golden_board.py`](run_logmel_golden_board.py) stages, flashes
  and runs [`../../sketches/logmel_golden`](../../sketches/logmel_golden).
  It dumps every frame, checks bit-exactness against the host build, and
  times one frame and full 1 s / 2 s windows.

Results (2026-10-28, five synthetic 1 s clips):

| FFT | max abs err | mean abs err | int8 differ | board |
|---|---|---|---|---|
| q15 | 2.48 | 0.049 | 11.7% (up to 33 levels) | not used |
| q31 | 0.0049 | 0.000053 | 0.32% (all +-1) | bit-exact with host |

q31 timing on the RP2040 (125 MHz, PCM in RAM): 4.63 ms per frame (one 10 ms
hop), 460.5 ms for a 1 s window in batch, 930.4 ms for 2 s.

The table and timing above are for the legacy front end.

NAS v1 results (2026-11-27, 5 synthetic + 5 real 1 s clips, the
`deployment/sample_64` manifest and `trial_001_dummy.tflite` input quantization,
scale 0.025071, zero point -22):

| | RP2040 (125 MHz) | ESP32-S3 (240 MHz) |
|---|---|---|
| frames per clip | 101 | 101 |
| board vs host q31 | bit-exact | bit-exact |
| max / mean abs log-mel err vs Python | 0.0037 / 0.000038 | same |
| int8 differ from Python | 0.019% (12 of 64,640, all +-1) | same |
| one frame (median) | 4.611 ms | 0.624 ms |
| 1 s window, batch | 474.6 ms (legacy 457.4) | 64.7 ms (legacy 62.35) |
| 2 s window, batch | 944.2 ms (legacy 924.1) | 128.7 ms (legacy 125.98) |

Dumps: `results/board_dump_nas_v1_q31_20261127_092611.txt`,
`results/xiao_esp32s3_board_dump_nas_v1_q31_20261127_110706.txt` (+ `.json`);
host: `results/host_nas_v1_sample64_trial001_q31_20261127_090957.json`. The
energy estimator reads these timings from
[`../energy/preprocessing.yaml`](../energy/preprocessing.yaml).

```bash
python analysis_scripts/rp2040_logmel/export_logmel_tables.py
# NAS v1 (needs a crest_integration checkout, e.g. git archive origin/crest_integration nas | tar -x -C <dir>):
python analysis_scripts/rp2040_logmel/golden_logmel.py --nas-repo <dir> --manifest manifest.json \
  --model model_int8.tflite [--wav clip1.wav ...]
python analysis_scripts/rp2040_logmel/run_logmel_golden_board.py --port /dev/ttyACM0 \
  --nas-repo <dir> --manifest manifest.json --model model_int8.tflite [--board xiao_esp32s3]
# Legacy:
python analysis_scripts/rp2040_logmel/golden_logmel.py --frontend legacy [--wav clip1.wav ...]
```

`test/test_rp2040_logmel.py` runs the nas_v1 reference test only when
`CREST_NAS_REPO` points at a crest_integration checkout.

NAS v1 at **128 mel bins** (2026-11-29, `CREST_LOGMEL_MELS=128`,
`crest_logmel_tables_128.h`; Ping-Hung's 128-mel cache manifest
`v1_1s_128_73277a68...` and the `mel_128` sample's `trial_001_dummy.tflite`
input quantization, scale 0.028215, zero point -36):

| | Host q31 | ESP32-S3 (240 MHz) | Pi 4, 1 thread | RP2040 (125 MHz, replacement board) |
|---|---|---|---|---|
| frames per clip | 101 | 101 | 101 | 101 |
| board vs host q31 | - | bit-exact | Pi int8 identical to host (real 128-mel stats, 2026-11-29) | bit-exact (10 clips, 2026-12-03) |
| max / mean abs log-mel err vs Python | 0.0065 / 0.000055 | same | - | same |
| int8 differ from Python | 0.027% (35 of 129,280, all +-1) | same | - | same |
| one frame | - | 0.651 ms (64 mel: 0.624) | - | 4.737 ms (64 mel: 4.633) |
| 1 s window | - | 69.15 ms (64 mel: 64.69) | 15.23 ms (64 mel: 10.06) | 493.60 ms (64 mel: 475.05) |
| 2 s window | - | 137.55 ms (64 mel: 128.68) | 23.45 ms (64 mel: 15.47) | 982.14 ms (64 mel: 945.18) |
| golden sketch flash / RAM | - | 1,180,480 / 152,572 B | - | 434,871 / 151,960 B |

Dumps: `results/host_nas_v1_128mel_mel128trial001_q31_20261129_150529.json`,
`results/xiao_esp32s3_board_dump_nas_v1_128mel_q31_20261129_150645.txt`
(+ `.json`); log in `results/logs/`.
RP2040 (2026-12-03, replacement board): dump `results/board_dump_nas_v1_128mel_q31_20261203_170819.txt`;
the 64-mel numbers in that column are this board's re-check (`results/board_dump_nas_v1_q31_20261203_170025.txt`,
+0.10 % vs the 2026-11-27 board). RAM: the 128-mel streaming pipeline (34,068 B) plus the runtime base
(50,512 B) leaves 140,420 B of the 225,000 B cap for the tensor arena; the mel_128 sample models need
~263 KB (trial_001) and ~2.8 MB (trial_003), so both are ram_limit on the RP2040.
