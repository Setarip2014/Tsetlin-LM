#!/usr/bin/env python3
"""
run_hf_demo.py — Run Adaptor-TM Stage 1 (0-FP C99 Control Plane + Pre-RoPE Neural KV Bank)
                 directly on a 100% Frozen HuggingFace Qwen2.5 / Llama Backbone
                 (Apple Silicon M5 Pro MPS or RTX 5070 Ti CUDA).

Example (M5 Pro / RTX 5070 Ti):
  python3 run_hf_demo.py --model Qwen/Qwen2.5-0.5B --w-stm 256 --stream-gap 4096
  python3 run_hf_demo.py --model Qwen/Qwen2.5-1.5B --w-stm 256 --snapshot my_qwen.adt1
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from adaptor_bridge import fnv1a_32
from backbone_hooks import HFAdaptorSession


DEMO_FACTS = [
    ("Project Apollo", "uses",          "PostgreSQL", "SQLite"),
    ("Analyst Maya",   "is located in", "Seattle",    "Denver"),
    ("Vault Horizon",  "assigned code", "badger",     "falcon"),
    ("Squad Griffin",  "reports to",    "Arthur",     "Elena"),
]

FILLER_PARAGRAPH = (
    "In everyday engineering discussions, teams often balance latency, reliability, "
    "and maintainability across multiple independent services. Documentation tends to "
    "evolve steadily as systems grow and operational requirements shift over time. "
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--w-stm", type=int, default=256)
    ap.add_argument("--top-k", type=int, default=12)
    ap.add_argument("--stream-gap", type=int, default=1024, help="Distractor tokens pushing facts past W_stm")
    ap.add_argument("--taps", default="", help="Optional comma-separated tapped layers (default: auto 1-pass detection)")
    ap.add_argument("--n-auto-taps", type=int, default=6)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--snapshot", default="", help="Optional .adt1 snapshot path to save/reload")
    args = ap.parse_args()

    taps = [int(x) for x in args.taps.split(",") if x.strip()] if args.taps else None
    print(f"[Adaptor-TM HF] Loading 100% frozen backbone: {args.model} (device={args.device}, W_stm={args.w_stm}) ...")
    sess = HFAdaptorSession(
        args.model, w_stm=args.w_stm, top_k=args.top_k, device=args.device, dtype=args.dtype,
        tapped_layers=taps, n_auto_taps=args.n_auto_taps,
    )
    tok = sess.tokenizer
    print(f"  Tapped induction layers: {sess.tapped_layers} / {sess.n_layers} (addr_layer={sess.addr_layer}) | slot_bytes={sess.quantizer.slot_bytes} B")

    sess.core.configure(
        learn_gate=1, learn_route=1, veto_enabled=1,
        static_beta=3.0, min_pop=12, tau_write=2.2,
        conflict_pop=48, conflict_harm=0.5, session_id=1,
    )

    # Session 1 (April): stream initial facts + long filler past W_stm
    print("\n[Session 1 — April] Streaming initial facts + filler past W_stm ...")
    t0 = time.perf_counter()
    for s, r, old_v, _ in DEMO_FACTS:
        ids = tok.encode(f"Note: {s} {r} {old_v}.", add_special_tokens=False)
        eh, rh = fnv1a_32(s), fnv1a_32(r)
        p_len = len(tok.encode(f"Note: {s} {r}", add_special_tokens=False))
        for j in range(len(ids) - 1):
            sess.step(ids[j], target_id=ids[j + 1], learn=True, adapt_enabled=True,
                      entity_hash=eh if j == p_len - 1 else 0,
                      rel_hash=rh if j == p_len - 1 else 0,
                      probe_when_closed=True, probe_beta=3.0)

    filler_ids = tok.encode(FILLER_PARAGRAPH * max(1, args.stream_gap // 32), add_special_tokens=False)[: args.stream_gap]
    sess.prefill_tokens(filler_ids, chunk_size=64, write_surprise=True, tau_write=2.8)
    print(f"  Ingested {len(filler_ids)} filler tokens in {time.perf_counter() - t0:.1f}s | stats={sess.core.stats()}")

    # Query after facts scrolled completely out of W_stm!
    print("\n[Check 1 — After W_stm Flush] Querying April facts from Adaptor-TM ...")
    for s, r, old_v, _ in DEMO_FACTS:
        prompt = f"Recall: {s} {r}"
        g_base = sess.generate(prompt, max_new_tokens=8, adapt_enabled=False).strip()
        g_ad = sess.generate(prompt, max_new_tokens=8, adapt_enabled=True).strip()
        print(f"  {prompt!r} (target={old_v!r})")
        print(f"    Base   : {g_base!r}")
        print(f"    Adaptor: {g_ad!r}")

    # Session 2 (December): stream superseding fact reversals -> VetoTM retracts April slots!
    print("\n[Session 2 — December] Streaming superseding updates (VetoTM retraction) ...")
    sess.core.set_session(2)
    sess.reset_stm()
    for s, r, _old_v, new_v in DEMO_FACTS:
        ids = tok.encode(f"Note: {s} {r} {new_v}.", add_special_tokens=False)
        eh, rh = fnv1a_32(s), fnv1a_32(r)
        p_len = len(tok.encode(f"Note: {s} {r}", add_special_tokens=False))
        for j in range(len(ids) - 1):
            sess.step(ids[j], target_id=ids[j + 1], learn=True, adapt_enabled=True,
                      entity_hash=eh if j == p_len - 1 else 0,
                      rel_hash=rh if j == p_len - 1 else 0,
                      probe_when_closed=True, probe_beta=3.0)

    print("\n[Check 2 — After December Reversals] Verifying 0% stale poisoning ...")
    for s, r, old_v, new_v in DEMO_FACTS:
        prompt = f"Recall: {s} {r}"
        g_ad = sess.generate(prompt, max_new_tokens=8, adapt_enabled=True).strip()
        print(f"  {prompt!r} -> Adaptor: {g_ad!r}  (new={new_v!r}, retracted_stale={old_v!r})")

    if args.snapshot:
        ok = sess.core.save(Path(args.snapshot))
        print(f"\nSaved Adaptor-TM snapshot -> {args.snapshot} (ok={ok})")
    print("Final Adaptor-TM stats:", sess.core.stats())


if __name__ == "__main__":
    main()
