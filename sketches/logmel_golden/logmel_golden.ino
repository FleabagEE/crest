// Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
// SPDX-License-Identifier: BSD-3-Clause
// On-device golden test and timing for the integer log-mel front end.
//
// Staged by analysis_scripts/rp2040_logmel/run_logmel_golden_board.py with:
//   common/crest_logmel.h, common/crest_logmel_tables.h  (front end)
//   common/crest_logmel_norm.h                             (default front end only)
//   golden_clips.h                                         (int16 test clips)
// Default: the NAS v1 front end (centered frames, per-mel normalization);
// -DCREST_LOGMEL_LEGACY=1: the old one (see crest_logmel.h).
// After START it:
//   1. dumps every clip's log-mel: "LM <clip> <frame> <mels x int32 Q16, hex LE>"
//      and int8 input: "Q8 <clip> <frame> <mels x int8, hex>";
//   2. times one frame (one 10 ms hop) over a whole clip:
//      "TIMING frame_us n=.. min=.. median=.. max=..";
//   3. times full windows computed in batch (all frames + int8 quantization)
//      for 1 s (101 frames; legacy 98) and 2 s (201; legacy 198):
//      "TIMING batch_1s_us runs=.. min=.. median=.. max=..";
//      (then batch_2s_us and batch_0.5s_us: 101 / 201 / 51 frames, NAS v1 centred framing);
// then prints DONE. PCM for timing is copied into RAM first (as mic DMA
// would deliver it); the dump reads clips from flash.
#include <Arduino.h>
#if defined(ARDUINO_ARCH_ESP32)
// No Chirale on ESP32: crest_logmel.h uses vendored kissfft sources
// (CREST_LOGMEL_VENDORED_KISSFFT, staged into common/kissfft/).
#include <WiFi.h>
#else
#include <Chirale_TensorFlowLite.h>
#endif

#ifndef CREST_LOGMEL_FFT_BITS
#define CREST_LOGMEL_FFT_BITS 32
#endif

#include "common/crest_logmel.h"
#include "golden_clips.h"

#ifndef GOLDEN_TIMING_RUNS
#define GOLDEN_TIMING_RUNS 5
#endif

namespace {

constexpr int kMaxSamples2s = 2 * CREST_LOGMEL_SAMPLE_RATE;
constexpr int kMaxFrames2s = CREST_LOGMEL_FRAMES(kMaxSamples2s);

int16_t g_pcm[kMaxSamples2s];
int8_t g_input[kMaxFrames2s * CREST_LOGMEL_NUM_MELS];
int32_t g_ln[CREST_LOGMEL_NUM_MELS];
uint32_t g_samples_us[kMaxFrames2s];

void PrintHex(const uint8_t* data, size_t n) {
  static const char kHex[] = "0123456789abcdef";
  char buf[2 * 4 * CREST_LOGMEL_NUM_MELS + 1];
  for (size_t i = 0; i < n; ++i) {
    buf[2 * i] = kHex[data[i] >> 4];
    buf[2 * i + 1] = kHex[data[i] & 0xF];
  }
  buf[2 * n] = '\0';
  Serial.println(buf);
}

void SortU32(uint32_t* v, int n) {
  for (int i = 1; i < n; ++i) {
    uint32_t x = v[i];
    int j = i - 1;
    while (j >= 0 && v[j] > x) {
      v[j + 1] = v[j];
      --j;
    }
    v[j + 1] = x;
  }
}

void PrintStats(const char* label, uint32_t* v, int n, const char* count_key) {
  SortU32(v, n);
  Serial.print("TIMING ");
  Serial.print(label);
  Serial.print(" ");
  Serial.print(count_key);
  Serial.print("=");
  Serial.print(n);
  Serial.print(" min=");
  Serial.print(v[0]);
  Serial.print(" median=");
  Serial.print(n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2);
  Serial.print(" max=");
  Serial.println(v[n - 1]);
}

// int8 model input for mel bin m of one frame's log-mel.
inline int8_t Quantize(const int32_t* ln_q16, int m) {
#if CREST_LOGMEL_LEGACY
  return crest_logmel::quantize(ln_q16[m], GOLDEN_INV_SCALE_Q24, GOLDEN_ZERO_POINT);
#else
  return crest_logmel::quantize(ln_q16[m], m);
#endif
}

// All frames of the first num_samples of g_pcm, quantized into g_input.
void BatchWindow(int num_samples) {
  const int frames = crest_logmel::num_frames(num_samples);
  for (int f = 0; f < frames; ++f) {
    crest_logmel::frame_at(g_pcm, num_samples, f, g_ln);
    int8_t* row = &g_input[f * CREST_LOGMEL_NUM_MELS];
    for (int m = 0; m < CREST_LOGMEL_NUM_MELS; ++m) {
      row[m] = Quantize(g_ln, m);
    }
  }
}

bool WaitForStart() {
  const uint32_t start = millis();
  while (millis() - start < 5000) {
    if (Serial.available()) {
      String line = Serial.readStringUntil('\n');
      line.trim();
      if (line.equalsIgnoreCase("START")) return true;
    }
    delay(5);
  }
  return false;
}

}  // namespace

void setup() {
  Serial.begin(115200);
  Serial.setTimeout(50);
  while (!Serial && millis() < 2000) {
    delay(10);
  }
  delay(500);
#if defined(ARDUINO_ARCH_ESP32)
  // Same measurement conditions as the latency sketch: radios off, 240 MHz.
  WiFi.mode(WIFI_OFF);
  btStop();
  setCpuFrequencyMhz(240);
#endif
  do {
    Serial.println("DUT READY");
  } while (!WaitForStart());

  const size_t state_bytes = crest_logmel::init();
  Serial.print("INFO fft_bits=");
  Serial.print(CREST_LOGMEL_FFT_BITS);
  Serial.print(" fft_state_bytes=");
  Serial.print(state_bytes);
  Serial.print(" clips=");
  Serial.print(GOLDEN_NUM_CLIPS);
  Serial.print(" legacy=");
  Serial.print(CREST_LOGMEL_LEGACY);
  Serial.print(" frames_1s=");
  Serial.print(crest_logmel::num_frames(CREST_LOGMEL_SAMPLE_RATE));
#if defined(ARDUINO_ARCH_ESP32)
  Serial.print(" cpu_mhz=");
  Serial.print(getCpuFrequencyMhz());
#endif
  Serial.println();
  if (state_bytes == 0) {
    Serial.println("ERROR fft state buffer too small");
    return;
  }

  // 1. Dump.
  for (int c = 0; c < GOLDEN_NUM_CLIPS; ++c) {
    const int frames = crest_logmel::num_frames(kGoldenClipLength[c]);
    for (int f = 0; f < frames; ++f) {
      crest_logmel::frame_at(kGoldenClips[c], kGoldenClipLength[c], f, g_ln);
      int8_t q[CREST_LOGMEL_NUM_MELS];
      for (int m = 0; m < CREST_LOGMEL_NUM_MELS; ++m) {
        q[m] = Quantize(g_ln, m);
      }
      Serial.print("LM ");
      Serial.print(kGoldenClipName[c]);
      Serial.print(" ");
      Serial.print(f);
      Serial.print(" ");
      PrintHex(reinterpret_cast<const uint8_t*>(g_ln), sizeof(g_ln));
      Serial.print("Q8 ");
      Serial.print(kGoldenClipName[c]);
      Serial.print(" ");
      Serial.print(f);
      Serial.print(" ");
      PrintHex(reinterpret_cast<const uint8_t*>(q), sizeof(q));
    }
  }

  // RAM PCM for timing: the last clip (a real or noise clip) tiled to 2 s.
  const int src = GOLDEN_NUM_CLIPS - 1;
  for (int i = 0; i < kMaxSamples2s; ++i) {
    g_pcm[i] = kGoldenClips[src][i % kGoldenClipLength[src]];
  }

  // 2. Per frame (one hop): every frame of a 1 s window, timed individually.
  const int frames_1s = crest_logmel::num_frames(CREST_LOGMEL_SAMPLE_RATE);
  for (int f = 0; f < frames_1s; ++f) {
    const uint32_t t0 = micros();
    crest_logmel::frame_at(g_pcm, CREST_LOGMEL_SAMPLE_RATE, f, g_ln);
    g_samples_us[f] = micros() - t0;
  }
  PrintStats("frame_us", g_samples_us, frames_1s, "n");

  // 3. Batch windows.
  // 0.5 s is appended (the L = 0.5 s study), so the 1 s / 2 s lines keep their order.
  const int window_samples[3] = {CREST_LOGMEL_SAMPLE_RATE, kMaxSamples2s, CREST_LOGMEL_SAMPLE_RATE / 2};
  const char* labels[3] = {"batch_1s_us", "batch_2s_us", "batch_0.5s_us"};
  for (int w = 0; w < 3; ++w) {
    uint32_t runs[GOLDEN_TIMING_RUNS];
    for (int r = 0; r < GOLDEN_TIMING_RUNS; ++r) {
      const uint32_t t0 = micros();
      BatchWindow(window_samples[w]);
      runs[r] = micros() - t0;
    }
    PrintStats(labels[w], runs, GOLDEN_TIMING_RUNS, "runs");
  }
  Serial.println("DONE");
}

void loop() {
  delay(1000);
}
