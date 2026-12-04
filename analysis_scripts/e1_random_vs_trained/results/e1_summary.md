# E1: dummy (random-weight) vs trained models, pilot_joint_4

Worker backends (10 timed runs after 3 warm-up, median; same arena search and PSRAM fallback). ESP32-S3 at 240 MHz, Pi 4 at 1 thread. RP2040 (Nano RP2040 Connect, replacement board, 125 MHz) measured 2026-12-03, same method.

| Trial | Board | Ops | Inference dummy ms | trained ms | diff % | RAM metric | dummy | trained | diff % |
|---|---|---|---|---|---|---|---|---|---|
| 001 | ESP32-S3 | ADD, CONV_2D, DEPTHWISE_CONV_2D, FULLY_CONNECTED, MAX_POOL_2D, MEAN, SOFTMAX | 128.923 | 128.926 | +0.00 | arena used B | 135,036 | 135,052 | +0.01 |
| | | | | | | static RAM B (internal_sram/internal_sram) | 283,228 | 283,228 | +0.00 |
| 001 | Pi4 | ADD, CONV_2D, DEPTHWISE_CONV_2D, FULLY_CONNECTED, MAX_POOL_2D, MEAN, SOFTMAX | 2.019 | 2.022 | +0.10 | peak RSS growth B | 10,960,896 | 10,956,800 | -0.04 |
| 002 | ESP32-S3 | ADD, CONV_2D, DEPTHWISE_CONV_2D, FULLY_CONNECTED, MAX_POOL_2D, MEAN, SOFTMAX | 151.463 | 151.508 | +0.03 | arena used B | 134,764 | 134,780 | +0.01 |
| | | | | | | static RAM B (internal_sram/internal_sram) | 283,228 | 283,228 | +0.00 |
| 002 | Pi4 | ADD, CONV_2D, DEPTHWISE_CONV_2D, FULLY_CONNECTED, MAX_POOL_2D, MEAN, SOFTMAX | 1.942 | 1.925 | -0.85 | peak RSS growth B | 11,051,008 | 11,051,008 | +0.00 |
| 004 | ESP32-S3 | ADD, CONV_2D, DEPTHWISE_CONV_2D, FULLY_CONNECTED, MAX_POOL_2D, MEAN, SOFTMAX | 597.410 | 596.647 | -0.13 | arena used B | 815,836 | 815,836 | +0.00 |
| | | | | | | static RAM B (psram/psram) | 46,168 | 46,168 | +0.00 |
| 004 | Pi4 | ADD, CONV_2D, DEPTHWISE_CONV_2D, FULLY_CONNECTED, MAX_POOL_2D, MEAN, SOFTMAX | 6.718 | 6.741 | +0.35 | peak RSS growth B | 12,128,256 | 12,128,256 | +0.00 |
| 001 | RP2040 | ADD, CONV_2D, DEPTHWISE_CONV_2D, FULLY_CONNECTED, MAX_POOL_2D, MEAN, SOFTMAX | 1,640.869 | 1,644.332 | +0.21 | arena used B | 135,236 | 135,252 | +0.01 |
| | | | | | | static RAM B (internal_sram/internal_sram) | 198,632 | 198,632 | +0.00 |
| 002 | RP2040 | ADD, CONV_2D, DEPTHWISE_CONV_2D, FULLY_CONNECTED, MAX_POOL_2D, MEAN, SOFTMAX | 1,466.916 | 1,468.639 | +0.12 | arena used B | 134,980 | 134,996 | +0.01 |
| | | | | | | static RAM B (internal_sram/internal_sram) | 197,608 | 197,608 | +0.00 |
| 004 | RP2040 (infeasible/infeasible: ram_limit/ram_limit) | ADD, CONV_2D, DEPTHWISE_CONV_2D, FULLY_CONNECTED, MAX_POOL_2D, MEAN, SOFTMAX | - | - | - | arena used B | - | - | - |

Largest inference difference: 0.85 % (threshold 5 %); RP2040 +0.21 % / +0.12 %. On the RP2040, trial 004 (~783 KB arena estimate) does not link in its 225,000 B static-RAM budget, so both versions are infeasible / ram_limit: the same verdict. Trial 004 on the ESP32-S3 needs an ~807 KB ESP-NN buffer, so both versions ran with an 801 KiB PSRAM arena.

The only structural difference: each trained model has one more constant tensor (the dummy's initial BatchNorm constants are deduplicated by the converter), +0.8-1.5 KB of file, +16 B of arena.

Per-run data: `e1_per_run_samples.csv` holds all 160 timed runs (10 per board, trial and variant; RP2040 added 2026-12-03; the medians above are their medians), and `e1_pi_conditions.csv` the Pi's run conditions (LiteRT 2.3.0, 1 thread, `performance` governor at 1.8 GHz, no throttling, 46.7-49.2 °C). Both are extracted from the per-trial bench files, which are kept out of git (backed up locally).
