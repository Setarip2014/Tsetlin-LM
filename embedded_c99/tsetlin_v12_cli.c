/*
 * Tsetlin-LM v12 — Standalone C99 CLI, Bit-Exact Validator & Latency Benchmark
 * ============================================================================
 * Compile: gcc -O3 -std=c99 -Wall -Wextra -Werror tsetlin_v12_sram.c tsetlin_v12_cli.c -o tsetlin_v12_cli
 * Usage:
 *   ./tsetlin_v12_cli --bench
 *   ./tsetlin_v12_cli --verify /tmp/v12_val12k_golden.bin
 *   ./tsetlin_v12_cli --demo
 *   ./tsetlin_v12_cli --prompt "once upon a time, there was a little boy named max." --k 4 --tokens 60
 */

#define _POSIX_C_SOURCE 200809L

#include "tsetlin_v12_sram.h"
#include "tsetlin_v12_weights_251kb.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void print_tok_cb(const char *s, size_t len, uint16_t tok_id, void *user) {
    (void)tok_id;
    (void)user;
    fwrite(s, 1, len, stdout);
}

static int run_verify(const char *golden_path) {
    FILE *fp = fopen(golden_path, "rb");
    if (!fp) {
        fprintf(stderr, "ERROR: cannot open golden file: %s\n", golden_path);
        return 1;
    }

    uint32_t hdr[4];
    if (fread(hdr, sizeof(uint32_t), 4, fp) != 4) {
        fprintf(stderr, "ERROR: truncated golden header\n");
        fclose(fp);
        return 1;
    }
    uint32_t va_text_len = hdr[0];
    uint32_t n_va_ids    = hdr[1];
    uint32_t n_y         = hdr[2];
    uint32_t V           = hdr[3];

    if (V != TSETLIN_V12_VOCAB || n_va_ids < 7u || n_y != n_va_ids - 6u) {
        fprintf(stderr, "ERROR: golden metadata mismatch (V=%u, n_va=%u, n_y=%u)\n", V, n_va_ids, n_y);
        fclose(fp);
        return 1;
    }

    char *va_text = (char *)malloc(va_text_len + 1u);
    uint16_t *va_ids_ref = (uint16_t *)malloc(n_va_ids * sizeof(uint16_t));
    uint16_t *va_ids_c   = (uint16_t *)malloc((n_va_ids + 64u) * sizeof(uint16_t));
    int32_t  *ref_row    = (int32_t  *)malloc(V * sizeof(int32_t));
    if (!va_text || !va_ids_ref || !va_ids_c || !ref_row) {
        fprintf(stderr, "ERROR: host validator OOM\n");
        fclose(fp);
        return 1;
    }

    if (fread(va_text, 1, va_text_len, fp) != va_text_len ||
        fread(va_ids_ref, sizeof(uint16_t), n_va_ids, fp) != n_va_ids) {
        fprintf(stderr, "ERROR: truncated golden payload\n");
        fclose(fp);
        return 1;
    }
    va_text[va_text_len] = '\0';

    const tsetlin_v12_model_t *m = &TSETLIN_V12_COMPACT251;

    /* 1. Verify 100% bit-exact C99 BPE-512 encoding on the entire 12,000-byte validation split */
    size_t n_enc = tsetlin_v12_bpe_encode(m, va_text, va_text_len, va_ids_c, n_va_ids + 64u);
    uint32_t bpe_mismatch = 0u;
    if (n_enc != n_va_ids) {
        bpe_mismatch++;
        fprintf(stderr, "BPE length mismatch: C=%zu vs Python=%u\n", n_enc, n_va_ids);
    } else {
        for (uint32_t i = 0u; i < n_va_ids; i++) {
            if (va_ids_c[i] != va_ids_ref[i]) {
                if (bpe_mismatch < 5u) {
                    fprintf(stderr, "BPE tok mismatch at %u: C=%u vs Py=%u\n", i, va_ids_c[i], va_ids_ref[i]);
                }
                bpe_mismatch++;
            }
        }
    }

    /* 2. Verify 100% bit-exact int32 logits across all 4,036 Val-12KB positions (2,066,432 logits!) */
    static tsetlin_v12_ctx_t ctx;
    tsetlin_v12_reset(&ctx, 17u);
    for (uint32_t k = 0u; k < 6u; k++) {
        tsetlin_v12_step_token(m, &ctx, va_ids_ref[k]);
    }

    int32_t sc_c[TSETLIN_V12_VOCAB];
    uint64_t logit_mismatches = 0ULL;
    int32_t  max_abs_diff = 0;
    uint32_t top1_ok = 0u, top3_ok = 0u;

    uint64_t t0 = now_ns();
    for (uint32_t i = 0u; i < n_y; i++) {
        if (fread(ref_row, sizeof(int32_t), V, fp) != V) {
            fprintf(stderr, "ERROR: truncated logits at pos %u\n", i);
            fclose(fp);
            return 1;
        }
        tsetlin_v12_predict_scores(m, &ctx, sc_c);

        uint16_t y_true = va_ids_ref[i + 6u];
        int32_t y_sc = sc_c[y_true];
        uint32_t strictly_higher = 0u;
        uint16_t best_id = 0u;
        int32_t best_sc = sc_c[0];

        for (uint32_t v = 0u; v < V; v++) {
            int32_t d = sc_c[v] - ref_row[v];
            if (d < 0) d = -d;
            if (d > 0) {
                if (logit_mismatches < 5ULL) {
                    fprintf(stderr, "Logit diff at pos=%u tok=%u: C=%d Py=%d\n", i, v, sc_c[v], ref_row[v]);
                }
                logit_mismatches++;
                if (d > max_abs_diff) max_abs_diff = d;
            }
            if (sc_c[v] > best_sc) {
                best_sc = sc_c[v];
                best_id = (uint16_t)v;
            }
            if (sc_c[v] > y_sc) {
                strictly_higher++;
            }
        }
        if (best_id == y_true) top1_ok++;
        if (strictly_higher < 3u) top3_ok++;

        tsetlin_v12_step_token(m, &ctx, y_true);
    }
    uint64_t dt_ns = now_ns() - t0;

    fclose(fp);
    free(va_text);
    free(va_ids_ref);
    free(va_ids_c);
    free(ref_row);

    printf("==================================================================================\n");
    printf("TSETLIN-LM v12 STANDALONE C99 BIT-EXACT VERIFICATION (Val-12KB = %u toks)\n", n_y);
    printf("==================================================================================\n");
    printf("  Static Model Size : %u bytes (%.2f KB) | Active Clauses: %u | NNZ W: %u + W_st: %u\n",
           m->model_bytes, (double)m->model_bytes / 1024.0, m->n_clauses, m->nnz_w, m->nnz_st);
    printf("  Runtime Context   : %zu bytes persistent + 2,048 B stack scratch = %zu B total SRAM\n",
           sizeof(tsetlin_v12_ctx_t), sizeof(tsetlin_v12_ctx_t) + 2048u);
    printf("  BPE-512 Parity    : %u / %u mismatches (%s)\n",
           bpe_mismatch, n_va_ids, bpe_mismatch == 0u ? "PASS - 100.000% BIT-EXACT" : "FAIL");
    printf("  Logit Parity      : %llu / %llu mismatches | max_abs_diff=%d (%s)\n",
           (unsigned long long)logit_mismatches, (unsigned long long)n_y * V, max_abs_diff,
           logit_mismatches == 0ULL ? "PASS - 100.000% BIT-EXACT" : "FAIL");
    printf("  Val-12KB Accuracy : Top-1 = %.1f%% (%u/%u) | Top-3 = %.1f%% (%u/%u)\n",
           100.0 * (double)top1_ok / (double)n_y, top1_ok, n_y,
           100.0 * (double)top3_ok / (double)n_y, top3_ok, n_y);
    printf("  Streaming Eval    : %.2f us/tok (%.0f tok/s) incl. 16B state + 5-ch echo\n",
           (double)dt_ns / 1000.0 / (double)n_y,
           (double)n_y * 1e9 / (double)(dt_ns ? dt_ns : 1ULL));

    return (bpe_mismatch == 0u && logit_mismatches == 0ULL) ? 0 : 1;
}

static void run_bench(void) {
    const tsetlin_v12_model_t *m = &TSETLIN_V12_COMPACT251;
    static tsetlin_v12_ctx_t ctx;
    tsetlin_v12_gen_cfg_t cfg = { 1u, 28, 110, 0u, 0u, 17u };

    const char *seed_prompt = "once upon a time, there was a little girl named lily.";
    uint16_t pids[64];
    size_t n_pr = tsetlin_v12_bpe_encode(m, seed_prompt, strlen(seed_prompt), pids, 64u);

    tsetlin_v12_reset(&ctx, 17u);
    for (size_t i = 0u; i < n_pr; i++) tsetlin_v12_step_token(m, &ctx, pids[i]);

    /* Warmup 100 tokens */
    for (int i = 0; i < 100; i++) {
        uint16_t nxt = tsetlin_v12_sample_next(m, &ctx, &cfg, (uint16_t)i);
        tsetlin_v12_step_token(m, &ctx, nxt);
    }

    const int N_BENCH = 4000;
    size_t total_bytes = 0u;
    volatile uint32_t sink = 0u;
    uint64_t t0 = now_ns();
    for (int i = 0; i < N_BENCH; i++) {
        uint16_t nxt = tsetlin_v12_sample_next(m, &ctx, &cfg, (uint16_t)(i & 63));
        tsetlin_v12_step_token(m, &ctx, nxt);
        size_t blen = 0u;
        (void)tsetlin_v12_token_str(m, nxt, &blen);
        total_bytes += blen;
        sink ^= (uint32_t)nxt;
    }
    uint64_t dt_ns = now_ns() - t0;
    (void)sink;

    double us_per_tok = (double)dt_ns / 1000.0 / (double)N_BENCH;
    double tok_per_s  = (double)N_BENCH * 1e9 / (double)(dt_ns ? dt_ns : 1ULL);
    double kb_per_s   = ((double)total_bytes / 1024.0) * 1e9 / (double)(dt_ns ? dt_ns : 1ULL);

    printf("==================================================================================\n");
    printf("TSETLIN-LM v12 STANDALONE C99 PURE-INTEGER DECODE BENCHMARK (Zero Floats / Zero Heap)\n");
    printf("==================================================================================\n");
    printf("  Model Footprint   : %u bytes (%.2f KB) | Persistent RAM: %zu B | Stack: 2,048 B\n",
           m->model_bytes, (double)m->model_bytes / 1024.0, sizeof(tsetlin_v12_ctx_t));
    printf("  Measured (%d tok) : %.2f us/tok | %.0f tok/s | %.1f KB/s (avg %.2f B/tok)\n",
           N_BENCH, us_per_tok, tok_per_s, kb_per_s, (double)total_bytes / (double)N_BENCH);
}

static void run_demo(void) {
    const tsetlin_v12_model_t *m = &TSETLIN_V12_COMPACT251;
    static tsetlin_v12_ctx_t ctx;
    const char *prompts[4] = {
        "once upon a time,",
        "once upon a time, there was a little boy named max.",
        "once upon a time, there was a little girl named lily.",
        "once upon a time, there was a little dragon named zorb.",
    };
    printf("==================================================================================\n");
    printf("TSETLIN-LM v12 STANDALONE C99 ZERO-FLOAT STORY GENERATION (251 KB Compact)\n");
    printf("==================================================================================\n");
    for (int i = 0; i < 4; i++) {
        tsetlin_v12_gen_cfg_t g_cfg = { 1u, 28, 110, 1u, 1u, 17u };
        tsetlin_v12_gen_cfg_t k_cfg = { 4u, 28, 110, 1u, 1u, (uint32_t)(41 + i * 37) };
        printf("\nPrompt '%s'\n", prompts[i]);
        printf("  [C99 GREEDY] -> ");
        tsetlin_v12_generate(m, &ctx, prompts[i], 60u, &g_cfg, print_tok_cb, NULL);
        printf("\n  [C99 INT-K4] -> ");
        tsetlin_v12_generate(m, &ctx, prompts[i], 60u, &k_cfg, print_tok_cb, NULL);
        printf("\n");
    }
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "--bench") == 0) {
        run_bench();
        return 0;
    }
    if (argc >= 3 && strcmp(argv[1], "--verify") == 0) {
        return run_verify(argv[2]);
    }
    if (argc >= 2 && strcmp(argv[1], "--demo") == 0) {
        run_demo();
        return 0;
    }
    if (argc >= 3 && strcmp(argv[1], "--prompt") == 0) {
        const char *prompt = argv[2];
        tsetlin_v12_gen_cfg_t cfg = { 4u, 28, 110, 1u, 1u, 42u };
        size_t n_toks = 60u;
        for (int i = 3; i + 1 < argc; i += 2) {
            if (strcmp(argv[i], "--k") == 0) cfg.top_k = (uint8_t)atoi(argv[i + 1]);
            else if (strcmp(argv[i], "--seed") == 0) cfg.seed = (uint32_t)strtoul(argv[i + 1], NULL, 10);
            else if (strcmp(argv[i], "--tokens") == 0) n_toks = (size_t)strtoul(argv[i + 1], NULL, 10);
        }
        static tsetlin_v12_ctx_t ctx;
        tsetlin_v12_generate(&TSETLIN_V12_COMPACT251, &ctx, prompt, n_toks, &cfg, print_tok_cb, NULL);
        printf("\n");
        return 0;
    }

    run_bench();
    run_demo();
    return 0;
}
