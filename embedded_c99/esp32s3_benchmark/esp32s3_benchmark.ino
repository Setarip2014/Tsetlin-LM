/*
 * Tsetlin-LM v12 (251.6 KB Native Compact) — Standalone ESP32-S3 SRAM Benchmark Sketch
 * ====================================================================================
 * ZERO floating-point operations | ZERO malloc/heap | ZERO PSRAM required
 *
 * Placement options:
 *   USE_INTERNAL_SRAM_WEIGHTS = 1 -> places ~250 KB weight tables directly in ESP32-S3
 *                                    internal SRAM (DRAM_ATTR) for zero Flash cache misses!
 *   USE_INTERNAL_SRAM_WEIGHTS = 0 -> keeps weight tables in Flash DROM (const, cached by
 *                                    ESP32-S3 DCache), using only ~3.1 KB total SRAM!
 *
 * Build with Arduino IDE (Board: ESP32S3 Dev Module, CPU Freq: 240 MHz) or PlatformIO:
 *   Copy `tsetlin_v12_sram.h`, `tsetlin_v12_sram.c`, and `tsetlin_v12_weights_251kb.h`
 *   into this sketch folder (or add `embedded_c99/` to build_src_flags / include path).
 */

#include <Arduino.h>
#include <esp_timer.h>

/* Set to 1 to pin the entire ~250 KB model inside ESP32-S3 internal SRAM (DRAM_ATTR).
 * Set to 0 to run from Flash DROM (~3.1 KB SRAM total, leaves >300 KB free DRAM for Wi-Fi/UI). */
#ifndef USE_INTERNAL_SRAM_WEIGHTS
  #define USE_INTERNAL_SRAM_WEIGHTS 0
#endif

#if USE_INTERNAL_SRAM_WEIGHTS
  #define TSETLIN_WEIGHT_ATTR DRAM_ATTR
#else
  #define TSETLIN_WEIGHT_ATTR
#endif

#if defined(__has_include) && __has_include("tsetlin_v12_sram.h")
  #include "tsetlin_v12_sram.h"
  #include "tsetlin_v12_weights_251kb.h"
  #include "tsetlin_v12_sram.c"
#else
  #include "../tsetlin_v12_sram.h"
  #include "../tsetlin_v12_weights_251kb.h"
  #include "../tsetlin_v12_sram.c"
#endif

static tsetlin_v12_ctx_t g_ctx;

static void serial_tok_cb(const char *tok_str, size_t tok_len, uint16_t tok_id, void *user) {
    (void)tok_id;
    (void)user;
    Serial.write((const uint8_t *)tok_str, tok_len);
}

static void run_esp32s3_benchmark(void) {
    const tsetlin_v12_model_t *m = &TSETLIN_V12_COMPACT251;
    tsetlin_v12_gen_cfg_t bench_cfg = { 1u, 28, 110, 0u, 0u, 17u };

    const char *seed_prompt = "once upon a time, there was a little girl named lily.";
    uint16_t pids[64];
    size_t n_pr = tsetlin_v12_bpe_encode(m, seed_prompt, strlen(seed_prompt), pids, 64u);

    tsetlin_v12_reset(&g_ctx, 17u);
    for (size_t i = 0u; i < n_pr; i++) {
        tsetlin_v12_step_token(m, &g_ctx, pids[i]);
    }

    /* Warmup 20 tokens */
    for (int i = 0; i < 20; i++) {
        uint16_t nxt = tsetlin_v12_sample_next(m, &g_ctx, &bench_cfg, (uint16_t)i);
        tsetlin_v12_step_token(m, &g_ctx, nxt);
    }

    const int N_TOK = 200;
    size_t total_bytes = 0u;
    int64_t t0_us = esp_timer_get_time();
    for (int i = 0; i < N_TOK; i++) {
        uint16_t nxt = tsetlin_v12_sample_next(m, &g_ctx, &bench_cfg, (uint16_t)(i & 63));
        tsetlin_v12_step_token(m, &g_ctx, nxt);
        size_t blen = 0u;
        (void)tsetlin_v12_token_str(m, nxt, &blen);
        total_bytes += blen;
    }
    int64_t dt_us = esp_timer_get_time() - t0_us;
    if (dt_us <= 0) dt_us = 1;

    uint32_t us_per_tok = (uint32_t)(dt_us / N_TOK);
    uint32_t tok_per_s  = (uint32_t)((int64_t)N_TOK * 1000000LL / dt_us);
    uint32_t bytes_per_s = (uint32_t)((int64_t)total_bytes * 1000000LL / dt_us);

    Serial.println("\n==============================================================");
    Serial.println("TSETLIN-LM v12 (251 KB) — ESP32-S3 PURE-INTEGER BENCHMARK");
    Serial.println("==============================================================");
    Serial.printf("  Weight Placement : %s\n",
                  USE_INTERNAL_SRAM_WEIGHTS ? "Internal SRAM (DRAM_ATTR)" : "Flash DROM (const + DCache)");
    Serial.printf("  CPU Frequency    : %u MHz\n", (unsigned)getCpuFrequencyMhz());
    Serial.printf("  Model Size       : %u bytes (%.2f KB) | Clauses: %u\n",
                  (unsigned)m->model_bytes, (double)m->model_bytes / 1024.0, (unsigned)m->n_clauses);
    Serial.printf("  Runtime Context  : %u bytes (+ 2,048 B stack scratch)\n", (unsigned)sizeof(g_ctx));
    Serial.printf("  Free Internal RAM: %u bytes\n", (unsigned)ESP.getFreeHeap());
    Serial.printf("  Decode Speed     : %u us/tok | %u tok/s | %u B/s (200 tokens)\n",
                  (unsigned)us_per_tok, (unsigned)tok_per_s, (unsigned)bytes_per_s);
    Serial.println("==============================================================\n");
}

void setup(void) {
    Serial.begin(115200);
    delay(1500);

    run_esp32s3_benchmark();

    const tsetlin_v12_model_t *m = &TSETLIN_V12_COMPACT251;
    tsetlin_v12_gen_cfg_t g_cfg = { 1u, 28, 110, 1u, 1u, 17u };
    tsetlin_v12_gen_cfg_t k_cfg = { 4u, 28, 110, 1u, 1u, 78u };

    Serial.print("[GREEDY] ");
    tsetlin_v12_generate(m, &g_ctx, "once upon a time, there was a little boy named max.", 60u,
                         &g_cfg, serial_tok_cb, NULL);
    Serial.println("\n");

    Serial.print("[INT-K4] ");
    tsetlin_v12_generate(m, &g_ctx, "once upon a time, there was a little dragon named zorb.", 60u,
                         &k_cfg, serial_tok_cb, NULL);
    Serial.println("\n\nType any lowercase story prompt + Enter:");
}

static char g_line[160];
static size_t g_line_len = 0u;
static uint32_t g_seed_counter = 101u;

void loop(void) {
    while (Serial.available() > 0) {
        int ch = Serial.read();
        if (ch == '\r') continue;
        if (ch == '\n') {
            g_line[g_line_len] = '\0';
            if (g_line_len > 0u) {
                tsetlin_v12_gen_cfg_t k_cfg = { 4u, 28, 110, 1u, 1u, g_seed_counter };
                g_seed_counter += 37u;
                Serial.print("\n> ");
                int64_t t0 = esp_timer_get_time();
                size_t ngen = tsetlin_v12_generate(&TSETLIN_V12_COMPACT251, &g_ctx,
                                                   g_line, 64u, &k_cfg, serial_tok_cb, NULL);
                int64_t dt = esp_timer_get_time() - t0;
                if (dt <= 0) dt = 1;
                Serial.printf("\n[%u toks in %u ms -> %u tok/s]\n\n",
                              (unsigned)ngen, (unsigned)(dt / 1000LL),
                              (unsigned)((int64_t)ngen * 1000000LL / dt));
            }
            g_line_len = 0u;
        } else if (g_line_len + 1u < sizeof(g_line)) {
            g_line[g_line_len++] = (char)ch;
        }
    }
}
