# ESP32-S3 power calibration, 2026-11-29

INA228 inline on the USB VBUS supply: laptop USB-A port → USB-A-to-jumper lead (VBUS red) → INA228 VIN+ →
15 mΩ shunt (marked R015) → VIN− → Plug B (Adafruit 5978) VBUS. GND and D+/D− go straight to Plug B. The INA228
VBUS pin is jumpered to VIN− (load side). The Pi 4 reads it over I2C bus 1 at 0x40
(`ina228_reader.py`, ADC range ±40.96 mV: 5.21 µA and about 26 µW per LSB, about 47 samples/s).

Raw windows are in `board_power_measured.yaml` (`boards.esp32s3.states`). The `P_active` / `P_listen` / `P_sleep`
blocks there are made by `record_power_measurement.py --summarize --offset-w -0.000309797`.

## Offset (nothing on Plug B)

    INA228_WINDOW label=offset_no_load window=1 t_start=1795997394.571 die_temp_c=23.38 shunt_ohms=0.015 adc_range=1 n=1409 seconds=29.991 rate_hz=46.95 volts_mean=5.10065 amps_mean=-6.07368e-05 amps_std=3.23124e-05 amps_min=-0.000166667 amps_max=4.6875e-05 power_w_mean=-0.000309797 power_w_std=0.000164815 current_lsb_a=5.20833e-06 power_resolution_w=2.65659e-05

−60.7 µA / −0.31 mW. This is subtracted from every window mean in the blocks. Raw windows are stored uncorrected.

## States (SC_5 1s firmware, 240 MHz, Wi-Fi/BT off; 10 s firmware settle + 30 s wait, then 3 × 60 s windows)

| State | Variant | Mean mW | Std mW (pooled) | Rate Hz | Duration s | Used as |
|---|---|---|---|---|---|---|
| Continuous inference | esp32s3_inference | 440.44 | 15.91 | 46.95 | 180 | P_active |
| Mic on, CPU idle | esp32s3_listen | 302.65 | 0.59 | 46.95 | 180 | P_listen |
| Mic off, CPU idle | esp32s3_idle_mic_off | 293.37 | 0.49 | 46.95 | 180 | (mic cost 9.3 mW) |
| Mic on + streaming log-mel | esp32s3_listen_logmel | 310.19 | 3.27 | 46.94 | 180 | duty-model check only |
| Light sleep, 1 s timer wakes | esp32s3_light_sleep | 167.82 | 13.98 | 46.95 | 180 | not used (suspect) |

Every window is in `board_power_measured.yaml`. The window-to-window spread is ≤2.5 mW for inference and ≤0.6 mW for the others.

## Duty-model check

The model gives P_listen_eff = P_listen + duty·(P_active − P_listen), with duty = frame_s / hop_s = 0.000624 / 0.01 = 0.0624.
- Predicted: 302.65 + 0.0624 × 137.79 = **311.25 mW**.
- Measured (listen_logmel): **310.19 mW**.

The model is +0.34% high on the total. On the log-mel increment it is +14% high (8.60 vs 7.54 mW). That is conservative
and small against the total. Frame rate confirmed afterwards from the firmware's END line (re-flash, 17:03):
`frames=6006 elapsed_ms=60001 frame_rate_hz=100 mic_rate_hz=16016 mic_peak=142`, i.e. one frame per 10 ms hop.

## Light sleep: suspect, not used; stays on the datasheet

Not re-measured, deliberately: our specs use S = L, where the streaming model never sleeps, so P_sleep does not
enter the energy. The YAML block says so. The one reading is kept for the record:

The reading was 167.8 mW / 33 mA at VBUS, about 7× the datasheet upper bound (25 mW), with a large spread. The board stayed
USB-enumerated, and no serial END line arrived in 140 s. Afterwards esptool could not reset it ("Timer expired" on RTS).
Wakes are therefore unconfirmed. A likely cause is that the USB-Serial/JTAG and PHY stay powered while a host is attached,
plus board overhead (unverified). `P_sleep` is marked `measured: false`, so the estimator keeps board_power.yaml's
datasheet range. If a spec ever uses S > L: power the board without D+/D− (VBUS and GND only), so it is not enumerated, and re-measure.

## Pi 4

Not measured on this harness: a laptop USB-A port cannot supply a Pi 4 reliably. `rpi4.P_listen` and
`P_active.threads_1` are `measured: false` blocks that point to the published figures in board_power.yaml.

## Worker energy, measured vs datasheet (DSCNN_64_SC_5_1s, ESP32-S3, inference 32.909 ms, L = 1 s)

| Stride S | Datasheet midpoint mJ [range] | Measured mJ [range] | energy_source | Diff |
|---|---|---|---|---|
| 1 s | 239.46 [120.83, 358.10] | 315.61 [315.18, 316.03] | measured | +31.8% |
| 2 s | 263.05 [132.09, 394.01] | 341.80 [332.95, 350.64] | estimated (P_sleep from datasheet) | +29.9% |

The measured value sits inside the datasheet range but 32% above its midpoint. The main cause is listening power: the
board idles at 303 mW at VBUS, against a datasheet midpoint of 222 mW. VBUS includes the board's regulator and USB
overhead, which the chip datasheet range does not.

## Driver

```bash
#!/usr/bin/env bash
# Flash each ESP32-S3 power variant through the INA228 harness and record 3 x 60 s windows.
set -u
cd /root/m202a/crest
source ~/miniforge3/etc/profile.d/conda.sh && conda activate crest
export ARDUINO_CLI_BIN=/root/m202a/crest/tools/bin/arduino-cli-j4
O=analysis_scripts/energy/results/power_measurements
for pair in esp32s3_inference:inference esp32s3_listen:listen esp32s3_idle_mic_off:idle_mic_off esp32s3_listen_logmel:listen_logmel esp32s3_light_sleep:sleep; do
  variant=${pair%%:*}; state=${pair##*:}
  port=$(python -c "from crest import hil_backends as hb; print(hb.find_port('ESP32-S3') or '')")
  echo "=== $variant -> $state (port ${port:-none}) $(date +%T)"
  if [ -z "$port" ]; then echo "ABORT: no ESP32-S3 port"; exit 2; fi
  python analysis_scripts/energy/prepare_power_firmware.py --upload "$variant" --port "$port" 2>&1 | grep -E "^upload" || { echo "ABORT: upload failed"; exit 3; }
  out=$O/esp32s3_${state}_$(date +%Y%m%d_%H%M%S).txt
  ssh -o BatchMode=yes rpi4@<pi-host> "python3 ~/ina228_reader.py --seconds 60 --windows 3 --wait-s 40 --label $variant" > "$out" 2>&1
  grep INA228_WINDOW "$out" | sed -E 's/.*(window=[0-9]+).* n=([0-9]+) seconds=([0-9.]+) rate_hz=([0-9.]+) volts_mean=([0-9.]+) amps_mean=([-0-9.e]+) amps_std=([-0-9.e]+).* power_w_mean=([-0-9.e]+) power_w_std=([-0-9.e]+).*/  \1 n=\2 s=\3 rate=\4 V=\5 A=\6 Astd=\7 W=\8 Wstd=\9/'
  python analysis_scripts/energy/record_power_measurement.py --board esp32s3 --state "$state" --from-file "$out" \
    --note "variant $variant; INA228 inline on USB-A VBUS (laptop port), 15 mOhm (R015), ADC +-40.96 mV; offset -60.7 uA / -0.31 mW (no load, 2026-11-29)" | tail -1
done
echo "ALL DONE $(date +%T)"
```

## Board left in

Re-flashed to the plain latency sketch (SC_5 1s, CREST_POWER_STATE 0) after the calibration. START → 100 runs,
32.885 ms (32.909 ms before). Recovering from the light-sleep firmware needed BOOT + RESET for the flash and
then one more RESET: after a manual BOOT entry, esptool's USB reset leaves the chip in the ROM bootloader.
