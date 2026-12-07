# Generated tables (compare_runs.py)

## 0. Integrity and settings

| Run | rows | contiguous 1..n | duplicate (trial, attempt) | finalized | pending | stray report/tmp on Drive | rows with restart_count > 0 | rows failing latency-sum / verify_outcome | objective policy |
|---|---|---|---|---|---|---|---|---|---|
| baseline1 | 150 | True | 0 | 150 | 0 | none | 114 | 0 | validation-macro-f1-window-energy-hil-outcomes-v3 |
| separate | 150 | True | 0 | 150 | 0 | report.gsheet | 62 | 0 | validation-macro-f1-window-energy-hil-outcomes-v3 |
| separate_Pi | 50 | True | 0 | 50 | 0 | none | none | 0 | validation-macro-f1-window-energy-hil-outcomes-v3 |
| random | 150 | True | 0 | 150 | 0 | none | 9, 81 | 0 | validation-macro-f1-window-energy-hil-outcomes-v3 |
| NoSkip | 150 | True | 0 | 150 | 0 | none | 1, 55, 103 | 0 | validation-macro-f1-window-energy-hil-outcomes-v3 |
| half_L | 150 | True | 0 | 150 | 0 | none | 137 | 0 | validation-macro-f1-window-energy-hil-outcomes-v3 |

config.txt settings (sections flattened):

| Run | sampler | sampler_seed | n_startup_trials | hw_selection | trials | measurement_timeout_s | skip_training | epochs | patience | L_s | S_s | mel_bins | platforms | feature fingerprints (64 / 128) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline1 | MOTPE | 42 | 30 | joint | 150 | 180 | True | 55 | 10 | 1.0 | 1.0 | [64, 128] | ['RP2040', 'ESP32-S3', 'Pi4'] | 637eb8a833 / 73277a68e9 |
| separate | MOTPE | 42 | 10 | separate | 150 | 240 | True | 55 | 10 | 1.0 | 1.0 | [64, 128] | ['RP2040', 'ESP32-S3', 'Pi4'] | 637eb8a833 / 73277a68e9 |
| separate_Pi | MOTPE | 42 | 10 | joint | 50 | 240 | True | 55 | 10 | 1.0 | 1.0 | [64, 128] | ['Pi4'] | 637eb8a833 / 73277a68e9 |
| random | Random | 42 | 30 | joint | 150 | 240 | True | 55 | 10 | 1.0 | 1.0 | [64, 128] | ['RP2040', 'ESP32-S3', 'Pi4'] | 637eb8a833 / 73277a68e9 |
| NoSkip | MOTPE | 42 | 30 | joint | 150 | 240 | False | 55 | 10 | 1.0 | 1.0 | [64, 128] | ['RP2040', 'ESP32-S3', 'Pi4'] | 637eb8a833 / 73277a68e9 |
| half_L | MOTPE | 42 | 30 | joint | 150 | 240 | True | 55 | 10 | 0.5 | 1.0 | [64, 128] | ['RP2040', 'ESP32-S3', 'Pi4'] | acd4376bb2 / 3f168e9086 |

`Study host=` lines in each run's nas.log (one per host start):

| Run | Time (UTC) | sampler | epochs | patience | L_s | S_s | skip_training | hw_selection | trials |
|---|---|---|---|---|---|---|---|---|---|
| baseline1 | 12-04 07:02 | MOTPE | 55 | 10 | 1.0 | 1.0 | True | joint | 150 |
| baseline1 | 12-05 03:07 | MOTPE | 55 | 10 | 1.0 | 1.0 | True | joint | 150 |
| baseline1 | 12-05 04:14 | MOTPE | 55 | 10 | 1.0 | 1.0 | True | joint | 150 |
| baseline1 | 12-05 04:18 | MOTPE | 55 | 10 | 1.0 | 1.0 | True | joint | 150 |
| separate | 12-05 04:36 | MOTPE | 55 | 10 | 1.0 | 1.0 | True | separate | 150 |
| separate | 12-05 07:49 | MOTPE | 55 | 10 | 1.0 | 1.0 | True | separate | 150 |
| separate_Pi | 12-05 18:58 | MOTPE | 55 | 10 | 1.0 | 1.0 | True | joint | 50 |
| random | 12-05 22:12 | Random | 55 | 10 | 1.0 | 1.0 | True | joint | 150 |
| random | 12-05 23:06 | Random | 55 | 10 | 1.0 | 1.0 | True | joint | 150 |
| random | 12-06 00:45 | Random | 55 | 10 | 1.0 | 1.0 | True | joint | 150 |
| random | 12-06 03:43 | Random | 55 | 10 | 1.0 | 1.0 | True | joint | 150 |
| NoSkip | 12-06 07:36 | MOTPE | 55 | 10 | 1.0 | 1.0 | False | joint | 150 |
| NoSkip | 12-06 07:51 | MOTPE | 55 | 10 | 1.0 | 1.0 | False | joint | 150 |
| NoSkip | 12-06 19:17 | MOTPE | 55 | 10 | 1.0 | 1.0 | False | joint | 150 |
| NoSkip | 12-06 23:17 | MOTPE | 55 | 10 | 1.0 | 1.0 | False | joint | 150 |
| half_L | 12-07 03:55 | MOTPE | 55 | 10 | 0.5 | 1.0 | True | joint | 150 |
| half_L | 12-07 08:36 | MOTPE | 55 | 10 | 0.5 | 1.0 | True | joint | 150 |

## 1. Accounting per run and board (COMPLETE = told to Optuna with values; FAIL = told as failed)

| Design | Board | Evaluations | COMPLETE | feasible | infeasible | FAIL |
|---|---|---|---|---|---|---|
| joint | RP2040 | 18 | 18 | 0 | 18 | 0 |
| joint | ESP32-S3 | 117 | 115 | 113 | 2 | 2 |
| joint | Pi4 | 15 | 14 | 14 | 0 | 1 |
| joint | all | 150 | 147 | 127 | 20 | 3 |
| separate | RP2040 | 50 | 48 | 0 | 48 | 2 |
| separate | ESP32-S3 | 50 | 42 | 42 | 0 | 8 |
| separate | Pi4 | 50 | 50 | 50 | 0 | 0 |
| separate | all | 150 | 140 | 92 | 48 | 10 |
| random | RP2040 | 53 | 52 | 0 | 52 | 1 |
| random | ESP32-S3 | 56 | 55 | 49 | 6 | 1 |
| random | Pi4 | 41 | 41 | 41 | 0 | 0 |
| random | all | 150 | 148 | 90 | 58 | 2 |
| noskip | RP2040 | 23 | 23 | 0 | 23 | 0 |
| noskip | ESP32-S3 | 106 | 106 | 100 | 6 | 0 |
| noskip | Pi4 | 21 | 21 | 21 | 0 | 0 |
| noskip | all | 150 | 150 | 121 | 29 | 0 |
| half_L | RP2040 | 17 | 17 | 2 | 15 | 0 |
| half_L | ESP32-S3 | 121 | 121 | 121 | 0 | 0 |
| half_L | Pi4 | 12 | 12 | 12 | 0 | 0 |
| half_L | all | 150 | 150 | 135 | 15 | 0 |

FAIL causes:

| Design (run) | Board | Trial | Cause |
|---|---|---|---|
| joint (baseline1) | ESP32-S3 | 143 | Drive sync: worker wrote a result, host never saw it (host timeout) |
| joint (baseline1) | ESP32-S3 | 144 | Drive sync: worker never saw the row as pending (host timeout) |
| joint (baseline1) | Pi4 | 147 | Pi governor not 'performance' (worker refused) |
| separate (separate) | RP2040 | 14 | Drive sync: worker never saw the row as pending (host timeout) |
| separate (separate) | RP2040 | 15 | Drive sync: worker never saw the row as pending (host timeout) |
| separate (separate) | ESP32-S3 | 68 | USB: upload hung, bench killed at 90 s (stuck esptool) |
| separate (separate) | ESP32-S3 | 69 | USB: upload hung, bench killed at 90 s (stuck esptool) |
| separate (separate) | ESP32-S3 | 70 | USB: upload hung, bench killed at 90 s (stuck esptool) |
| separate (separate) | ESP32-S3 | 71 | USB: upload hung, bench killed at 90 s (stuck esptool) |
| separate (separate) | ESP32-S3 | 72 | USB: upload hung, bench killed at 90 s (stuck esptool) |
| separate (separate) | ESP32-S3 | 73 | USB: upload hung, bench killed at 90 s (stuck esptool) |
| separate (separate) | ESP32-S3 | 74 | USB: upload hung, bench killed at 90 s (stuck esptool) |
| separate (separate) | ESP32-S3 | 75 | USB: board off the bus (usbip re-attach) |
| random (random) | ESP32-S3 | 1 | Drive sync: worker saw the row late; host timed out mid-measurement |
| random (random) | RP2040 | 40 | Drive sync: worker wrote a result, host never saw it (host timeout) |

Excluded (not in any design): separate's original Pi segment, trials 101-150: {'Network: Pi unreachable': 46}.

Infeasible COMPLETE evaluations by reason:

| Design | Board | ram_limit | latency_limit | other |
|---|---|---|---|---|
| joint | RP2040 | 12 | 6 | 0 |
| joint | ESP32-S3 | 0 | 2 | 0 |
| joint | Pi4 | 0 | 0 | 0 |
| separate | RP2040 | 43 | 5 | 0 |
| separate | ESP32-S3 | 0 | 0 | 0 |
| separate | Pi4 | 0 | 0 | 0 |
| random | RP2040 | 46 | 6 | 0 |
| random | ESP32-S3 | 0 | 6 | 0 |
| random | Pi4 | 0 | 0 | 0 |
| noskip | RP2040 | 20 | 3 | 0 |
| noskip | ESP32-S3 | 0 | 6 | 0 |
| noskip | Pi4 | 0 | 0 | 0 |
| half_L | RP2040 | 8 | 7 | 0 |
| half_L | ESP32-S3 | 0 | 0 | 0 |
| half_L | Pi4 | 0 | 0 | 0 |

## 2. Energy on a common basis

Basis A: datasheet power, all boards. Basis B: measured ESP32-S3 active/listen + datasheet sleep; RP2040, Pi datasheet. Written energies are in trials.csv (`energy_mj_written`) but are not compared.

| Design | Board | valid rows | median written (mJ) | median A (mJ) | median B (mJ) | energy_source under B |
|---|---|---|---|---|---|---|
| joint | ESP32-S3 | 113 | 327.9 | 256.5 | 327.9 | {'measured': 113} |
| joint | Pi4 | 14 | 2816.8 | 2816.8 | 2816.8 | {'estimated': 14} |
| separate | ESP32-S3 | 42 | 336.2 | 268.1 | 336.2 | {'measured': 42} |
| separate | Pi4 | 50 | 2819.0 | 2819.0 | 2819.0 | {'estimated': 50} |
| random | ESP32-S3 | 49 | 349.5 | 286.5 | 349.5 | {'measured': 49} |
| random | Pi4 | 41 | 2825.6 | 2825.6 | 2825.6 | {'estimated': 41} |
| noskip | ESP32-S3 | 100 | 348.9 | 285.7 | 348.9 | {'measured': 100} |
| noskip | Pi4 | 21 | 2826.0 | 2826.0 | 2826.0 | {'estimated': 21} |
| half_L | RP2040 | 2 | 222.8 | 222.8 | 222.8 | {'estimated': 2} |
| half_L | ESP32-S3 | 121 | 202.1 | 160.7 | 202.1 | {'estimated': 119, 'measured': 2} |
| half_L | Pi4 | 12 | 2807.4 | 2807.4 | 2807.4 | {'estimated': 12} |

Fronts and hypervolume (reference F1 0, 7,500 mJ):

| Basis | Design | Board | feasible | front (distinct archs) | HV | best F1 | lowest energy (mJ) |
|---|---|---|---|---|---|---|---|
| A | joint | all | 127 | 9 (5) | 5555 | 0.7660 | 247.0 |
| A | joint | RP2040 | 0 | - | 0 | - | - |
| A | joint | ESP32-S3 | 113 | 9 (5) | 5555 | 0.7660 | 247.0 |
| A | joint | Pi4 | 14 | 4 (4) | 3477 | 0.7419 | 2812.6 |
| A | separate | all | 92 | 8 (8) | 5494 | 0.7691 | 250.7 |
| A | separate | RP2040 | 0 | - | 0 | - | - |
| A | separate | ESP32-S3 | 42 | 7 (7) | 5347 | 0.7377 | 250.7 |
| A | separate | Pi4 | 50 | 6 (6) | 3605 | 0.7691 | 2813.2 |
| A | random | all | 90 | 9 (9) | 5442 | 0.7604 | 256.9 |
| A | random | RP2040 | 0 | - | 0 | - | - |
| A | random | ESP32-S3 | 49 | 5 (5) | 5323 | 0.7350 | 256.9 |
| A | random | Pi4 | 41 | 6 (6) | 3564 | 0.7604 | 2812.7 |
| A | noskip | all | 121 | 13 (9) | 5642 | 0.7779 | 244.9 |
| A | noskip | RP2040 | 0 | - | 0 | - | - |
| A | noskip | ESP32-S3 | 100 | 13 (9) | 5642 | 0.7779 | 244.9 |
| A | noskip | Pi4 | 21 | 5 (5) | 3556 | 0.7588 | 2813.8 |
| A | half_L | all | 135 | 15 (7) | 5568 | 0.7566 | 138.7 |
| A | half_L | RP2040 | 2 | 1 (1) | 5099 | 0.7004 | 220.1 |
| A | half_L | ESP32-S3 | 121 | 15 (7) | 5568 | 0.7566 | 138.7 |
| A | half_L | Pi4 | 12 | 3 (3) | 3553 | 0.7566 | 2804.5 |
| B | joint | all | 127 | 9 (5) | 5498 | 0.7660 | 321.0 |
| B | joint | RP2040 | 0 | - | 0 | - | - |
| B | joint | ESP32-S3 | 113 | 9 (5) | 5498 | 0.7660 | 321.0 |
| B | joint | Pi4 | 14 | 4 (4) | 3477 | 0.7419 | 2812.6 |
| B | separate | all | 92 | 8 (8) | 5441 | 0.7691 | 323.7 |
| B | separate | RP2040 | 0 | - | 0 | - | - |
| B | separate | ESP32-S3 | 42 | 7 (7) | 5294 | 0.7377 | 323.7 |
| B | separate | Pi4 | 50 | 6 (6) | 3605 | 0.7691 | 2813.2 |
| B | random | all | 90 | 9 (9) | 5390 | 0.7604 | 328.2 |
| B | random | RP2040 | 0 | - | 0 | - | - |
| B | random | ESP32-S3 | 49 | 5 (5) | 5271 | 0.7350 | 328.2 |
| B | random | Pi4 | 41 | 6 (6) | 3564 | 0.7604 | 2812.7 |
| B | noskip | all | 121 | 13 (9) | 5584 | 0.7779 | 319.6 |
| B | noskip | RP2040 | 0 | - | 0 | - | - |
| B | noskip | ESP32-S3 | 100 | 13 (9) | 5584 | 0.7779 | 319.6 |
| B | noskip | Pi4 | 21 | 5 (5) | 3556 | 0.7588 | 2813.8 |
| B | half_L | all | 135 | 15 (7) | 5538 | 0.7566 | 178.6 |
| B | half_L | RP2040 | 2 | 1 (1) | 5099 | 0.7004 | 220.1 |
| B | half_L | ESP32-S3 | 121 | 15 (7) | 5538 | 0.7566 | 178.6 |
| B | half_L | Pi4 | 12 | 3 (3) | 3553 | 0.7566 | 2804.5 |

Front points, basis B:

| Design | Trial | Board | mel | F1 (val) | test F1 | energy B (mJ) | energy A (mJ) |
|---|---|---|---|---|---|---|---|
| joint | baseline1 131 | ESP32-S3 | 64 | 0.6782 | 0.6845 | 321.0 | 247.0 |
| joint | baseline1 132 | ESP32-S3 | 64 | 0.6782 | 0.6845 | 321.0 | 247.0 |
| joint | baseline1 141 | ESP32-S3 | 64 | 0.7082 | 0.7057 | 322.7 | 249.4 |
| joint | baseline1 79 | ESP32-S3 | 64 | 0.7480 | 0.6532 | 323.5 | 250.5 |
| joint | baseline1 103 | ESP32-S3 | 64 | 0.7480 | 0.6532 | 323.5 | 250.5 |
| joint | baseline1 66 | ESP32-S3 | 64 | 0.7526 | 0.7068 | 334.5 | 265.6 |
| joint | baseline1 67 | ESP32-S3 | 64 | 0.7526 | 0.7068 | 334.5 | 265.6 |
| joint | baseline1 31 | ESP32-S3 | 64 | 0.7660 | 0.7158 | 340.4 | 273.8 |
| joint | baseline1 59 | ESP32-S3 | 64 | 0.7660 | 0.7158 | 340.4 | 273.8 |
| separate | separate 67 | ESP32-S3 | 64 | 0.6570 | 0.6685 | 323.7 | 250.7 |
| separate | separate 58 | ESP32-S3 | 64 | 0.6918 | 0.6898 | 324.2 | 251.3 |
| separate | separate 98 | ESP32-S3 | 64 | 0.7067 | 0.6734 | 326.4 | 254.5 |
| separate | separate 81 | ESP32-S3 | 64 | 0.7103 | 0.7109 | 334.8 | 266.1 |
| separate | separate 90 | ESP32-S3 | 64 | 0.7227 | 0.6641 | 337.5 | 269.9 |
| separate | separate 77 | ESP32-S3 | 64 | 0.7369 | 0.7094 | 338.3 | 270.9 |
| separate | separate 82 | ESP32-S3 | 64 | 0.7377 | 0.7570 | 358.6 | 299.0 |
| separate | separate_Pi 33 | Pi4 | 64 | 0.7691 | 0.7476 | 2817.1 | 2817.1 |
| random | random 98 | ESP32-S3 | 64 | 0.6787 | 0.6391 | 328.2 | 256.9 |
| random | random 48 | ESP32-S3 | 64 | 0.6890 | 0.6941 | 334.1 | 265.2 |
| random | random 61 | ESP32-S3 | 64 | 0.6967 | 0.7009 | 335.5 | 267.1 |
| random | random 136 | ESP32-S3 | 64 | 0.7146 | 0.7504 | 336.4 | 268.3 |
| random | random 66 | ESP32-S3 | 64 | 0.7350 | 0.7288 | 338.1 | 270.6 |
| random | random 14 | Pi4 | 64 | 0.7360 | 0.7081 | 2815.0 | 2815.0 |
| random | random 52 | Pi4 | 64 | 0.7400 | 0.7208 | 2821.6 | 2821.6 |
| random | random 128 | Pi4 | 128 | 0.7580 | 0.7208 | 2825.6 | 2825.6 |
| random | random 5 | Pi4 | 128 | 0.7604 | 0.7168 | 2826.6 | 2826.6 |
| noskip | NoSkip 118 | ESP32-S3 | 64 | 0.6703 | 0.5996 | 319.6 | 244.9 |
| noskip | NoSkip 119 | ESP32-S3 | 64 | 0.6703 | 0.5996 | 319.6 | 244.9 |
| noskip | NoSkip 117 | ESP32-S3 | 64 | 0.7103 | 0.7201 | 319.8 | 245.3 |
| noskip | NoSkip 128 | ESP32-S3 | 64 | 0.7105 | 0.7180 | 320.4 | 246.1 |
| noskip | NoSkip 97 | ESP32-S3 | 64 | 0.7393 | 0.7116 | 326.9 | 255.2 |
| noskip | NoSkip 100 | ESP32-S3 | 64 | 0.7393 | 0.7116 | 326.9 | 255.2 |
| noskip | NoSkip 40 | ESP32-S3 | 64 | 0.7411 | 0.7056 | 330.8 | 260.6 |
| noskip | NoSkip 98 | ESP32-S3 | 64 | 0.7433 | 0.7514 | 331.2 | 261.1 |
| noskip | NoSkip 36 | ESP32-S3 | 64 | 0.7469 | 0.7105 | 337.7 | 270.0 |
| noskip | NoSkip 22 | ESP32-S3 | 64 | 0.7480 | 0.7537 | 339.5 | 272.5 |
| noskip | NoSkip 60 | ESP32-S3 | 128 | 0.7779 | 0.6933 | 362.0 | 303.8 |
| noskip | NoSkip 61 | ESP32-S3 | 128 | 0.7779 | 0.6933 | 362.0 | 303.8 |
| noskip | NoSkip 109 | ESP32-S3 | 128 | 0.7779 | 0.6933 | 362.0 | 303.8 |
| half_L | half_L 121 | ESP32-S3 | 64 | 0.6317 | 0.5585 | 178.6 | 138.7 |
| half_L | half_L 88 | ESP32-S3 | 64 | 0.6624 | 0.6216 | 179.3 | 139.4 |
| half_L | half_L 87 | ESP32-S3 | 64 | 0.7004 | 0.6740 | 179.6 | 139.7 |
| half_L | half_L 124 | ESP32-S3 | 64 | 0.7004 | 0.6740 | 179.6 | 139.7 |
| half_L | half_L 61 | ESP32-S3 | 64 | 0.7031 | 0.6524 | 192.6 | 151.8 |
| half_L | half_L 62 | ESP32-S3 | 64 | 0.7031 | 0.6524 | 192.6 | 151.8 |
| half_L | half_L 58 | ESP32-S3 | 64 | 0.7227 | 0.6921 | 196.7 | 155.6 |
| half_L | half_L 129 | ESP32-S3 | 64 | 0.7227 | 0.6921 | 196.7 | 155.6 |
| half_L | half_L 141 | ESP32-S3 | 64 | 0.7227 | 0.6921 | 196.7 | 155.6 |
| half_L | half_L 142 | ESP32-S3 | 64 | 0.7227 | 0.6921 | 196.7 | 155.6 |
| half_L | half_L 144 | ESP32-S3 | 64 | 0.7395 | 0.7236 | 203.2 | 161.7 |
| half_L | half_L 21 | ESP32-S3 | 64 | 0.7566 | 0.7295 | 210.4 | 168.4 |
| half_L | half_L 80 | ESP32-S3 | 64 | 0.7566 | 0.7295 | 210.4 | 168.4 |
| half_L | half_L 105 | ESP32-S3 | 64 | 0.7566 | 0.7295 | 210.4 | 168.4 |
| half_L | half_L 116 | ESP32-S3 | 64 | 0.7566 | 0.7295 | 210.4 | 168.4 |

## Q1. Joint (baseline1) vs separate, same 150 evaluations

Basis A, HV after 10 / 30 / 50 / 100 / 150: joint 5334 / 5435 / 5548 / 5553 / 5555; separate as run 0 / 0 / 0 / 5347 / 5494; separate interleaved 5238 / 5271 / 5307 / 5494 / 5494.

Basis B, HV after 10 / 30 / 50 / 100 / 150: joint 5286 / 5382 / 5493 / 5497 / 5498; separate as run 0 / 0 / 0 / 5294 / 5441; separate interleaved 5195 / 5219 / 5254 / 5441 / 5441.

- ESP32-S3 best F1: joint 0.7660 vs separate 0.7377 (Δ +0.0282).
- Pi4 best F1: joint 0.7419 vs separate 0.7691 (Δ -0.0273).

## Q2. TPE (baseline1) vs Random (random)

Basis A, HV after 10 / 30 / 60 / 100 / 150: TPE 5334 / 5435 / 5551 / 5553 / 5555; Random 5361 / 5403 / 5404 / 5442 / 5442.

Basis B, HV after 10 / 30 / 60 / 100 / 150: TPE 5286 / 5382 / 5496 / 5497 / 5498; Random 5317 / 5354 / 5354 / 5389 / 5390.

| Sampler | Board | evals | evals 31-150 (after start-up) | infeasible | infeasible in 31-150 | FAIL | best F1 |
|---|---|---|---|---|---|---|---|
| joint | RP2040 | 18 | 10 | 18 | 10 | 0 | nan |
| joint | ESP32-S3 | 117 | 102 | 2 | 0 | 2 | 0.7660 |
| joint | Pi4 | 15 | 8 | 0 | 0 | 1 | 0.7419 |
| joint | all | 150 | 120 | 20 | 10 | 3 | 0.7660 |
| random | RP2040 | 53 | 40 | 52 | 39 | 1 | nan |
| random | ESP32-S3 | 56 | 46 | 6 | 5 | 1 | 0.7350 |
| random | Pi4 | 41 | 34 | 0 | 0 | 0 | 0.7604 |
| random | all | 150 | 120 | 58 | 44 | 2 | 0.7604 |

- Identical proposals baseline1 vs random: 9 of 150 (trials [1, 2, 3, 4, 5]...).

## Q3. skip_training: baseline1 (on) vs NoSkip (off)

- Proposals: baseline1 and NoSkip agree on 2 of 150 trials; the first difference is at trial 2.
- Why the proposals diverge: each host session builds its sampler with seed = sampler_seed + completed trials (nas/search.py:47-48, run.py:628-630), so any host restart starts a new stream. NoSkip restarted after trial 1 (Study lines 07:36 and 07:51), so the two runs are not paired beyond trial 1.
- Objective of an infeasible trial is F1 0 + penalty energy in both runs (skip_training changes only whether its training is stopped early, not what Optuna is told).

Training noise, from architectures trained independently in two different L = 1 s runs (each run has its own training_cache; cache hits excluded):

- 40 cross-run pairs: |ΔF1| median 0.0161, mean 0.0170, 90th percentile 0.0353, max 0.0499; 13 of 40 are >= 0.02.

Training cost in epochs (independent of Colab GPU speed; cache hits excluded):

| Run | trainings | epochs, all | epochs on non-valid trials (trials) | trainings stopped early | median s/epoch (GPU speed) |
|---|---|---|---|---|---|
| baseline1 | 137 | 3736 | 393 (23) | 16 | 3.1 |
| NoSkip | 141 | 4350 | 831 (27) | 0 | 7.4 |
| random | 150 | 3317 | 605 (60) | 55 | 6.2 |
| half_L | 131 | 3686 | 325 (15) | 8 | 1.9 |

| Run | active host time (h) | training, all trials (h) | training on non-valid trials (h) | trainings cut short | measurement (h) | host failures |
|---|---|---|---|---|---|---|
| baseline1 | 4.91 | 3.96 | 0.42 | 16 | 1.55 | 3 |
| NoSkip | 11.38 | 10.19 | 2.59 | 0 | 2.23 | 3 |

Training status counts: joint: {('completed', '0'): 134, ('canceled', '1'): 16}; noskip: {('completed', '0'): 150}

## Q4. Window length: baseline1 (L = 1 s) vs half_L (L = 0.5 s), S = 1 s

| Board | Run | trials | feasible | log-mel (ms) | inference median, feasible (ms) | latency median, feasible (ms) | best F1 | median F1, feasible | median energy A / B (mJ) |
|---|---|---|---|---|---|---|---|---|---|
| RP2040 | joint | 18 | 0 | 474.591 | nan | nan | nan | nan | nan / nan |
| RP2040 | half_L | 17 | 2 | 239.851, 249.045 | 590.7 | 830.5 | 0.7004 | 0.6709 | 222.8 / 222.8 |
| ESP32-S3 | joint | 117 | 113 | 64.692, 69.147 | 128.2 | 192.9 | 0.7660 | 0.6917 | 256.5 / 327.9 |
| ESP32-S3 | half_L | 121 | 121 | 32.686, 34.921 | 89.8 | 122.4 | 0.7566 | 0.6837 | 160.7 / 202.1 |
| Pi4 | joint | 15 | 14 | 10.061, 15.231 | 3.9 | 14.0 | 0.7419 | 0.6869 | 2816.8 / 2816.8 |
| Pi4 | half_L | 12 | 12 | 11.244, 7.257 | 2.5 | 10.1 | 0.7566 | 0.6890 | 2807.4 / 2807.4 |

- joint RP2040 outcomes: {'ram_limit': 12, 'latency_limit': 6}
- joint mel_bins chosen: {'64': 124, '128': 26}

- half_L RP2040 outcomes: {'ram_limit': 8, 'latency_limit': 7, 'valid': 2}
- half_L mel_bins chosen: {'64': 127, '128': 23}
- half_L feasible RP2040: trial 86, 64 mel, inference 715.314 ms + log-mel 239.851 ms = 955.165 ms; F1 0.6413; energy A 225.5 / B 225.5 mJ.
  Same inference at L = 1 s would need 1190.1 ms (64-mel 1 s window 474.743 ms) > 1000: infeasible.
- half_L feasible RP2040: trial 99, 64 mel, inference 466.024 ms + log-mel 239.851 ms = 705.875 ms; F1 0.7004; energy A 220.1 / B 220.1 mJ.
  Same inference at L = 1 s would need 940.8 ms (64-mel 1 s window 474.743 ms) <= 1000.

ESP32-S3 sleep sensitivity (half_L sleeps S - L - t per period; baseline1 never sleeps): datasheet P_sleep midpoint 16.3 mW vs the INA228 light-sleep reading over USB 167.5 mW (USB-JTAG alive, so an upper bound).

| Run | ESP32-S3 valid | median energy B (mJ) | median B with USB-measured sleep (mJ) | lowest B | lowest B, USB sleep |
|---|---|---|---|---|---|
| joint | 113 | 327.9 | 327.9 | 321.0 | 321.0 |
| half_L | 121 | 202.1 | 264.1 | 178.6 | 248.9 |
- half_L valid rows where compute overlaps listening (inference > S - L = 500 ms): [('9', 'ESP32-S3'), ('29', 'ESP32-S3'), ('86', 'RP2040')]

## Host time per run

| Run | first study start → last tell (UTC) | active host time to its last trial (h) | host failures |
|---|---|---|---|
| baseline1 | 12-04 07:02 → 12-05 04:27 | 4.91 | 3 |
| separate | 12-05 04:36 → 12-05 10:15 | 4.34 | 1 |
| separate_Pi | 12-05 18:58 → 12-05 22:06 | 3.14 | 0 |
| random | 12-05 22:12 → 12-06 07:34 | 8.64 | 2 |
| NoSkip | 12-06 07:36 → 12-07 02:44 | 11.38 | 3 |
| half_L | 12-07 03:55 → 12-07 09:02 | 4.13 | 1 |
