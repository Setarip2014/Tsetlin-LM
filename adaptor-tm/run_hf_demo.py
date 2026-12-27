#!/usr/bin/env python3
"""
run_hf_demo.py — Run Adaptor-TM Stage 1 (0-FP C99 Control Plane + Pre-RoPE Neural KV Bank)
                 directly on a 100% Frozen HuggingFace Qwen2.5 / Llama Backbone
                 (Apple Silicon M5 Pro MPS, RTX 5070 Ti CUDA, or CPU).

Features:
  - Automatic 1-pass zero-leakage induction-head discovery (`detect_induction_layers`).
  - Hard `episode_id` boundary isolation (stops cross-fact bleeding like "SeattleNote Vault Horizon..."
    while preserving single-fact multi-token completions like "Denver, Colorado.").
  - Full verbose per-query diagnostics: (top1_pop, top2_pop, top8_pop, gate_vote, beta,
    retrieved_tok, active_status, episode_id, n_ret) to pinpoint GateTM / VetoTM / BPE behavior.

Examples (RTX 5070 Ti / M5 Pro):
  python3 run_hf_demo.py --model Qwen/Qwen2.5-1.5B --dtype bfloat16 --w-stm 256 --stream-gap 4096
  python3 run_hf_demo.py --model Qwen/Qwen2.5-7B   --dtype bfloat16 --w-stm 256 --stream-gap 4096
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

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


def fmt_diag(d: dict | None) -> str:
    if not d:
        return "diag=None"
    status = "ACTIVE" if d["top1_active"] else ("VETOED" if (d["top1_flags"] & 0x04) else "INACTIVE")
    vp_s = f" mounted_ep={d['mounted_ep']} kv={d['ep_kv_mib']:.1f}MiB" if "mounted_ep" in d else ""
    return (
        f"top1_pop={d['top1_pop']} top2={d['top2_pop']} top8={d['top8_pop']} "
        f"gvote={d['gate_vote']}(eff={d['eff_gate_vote']},{d['gate_branch']},+{d['gate_pos_updates']}/-{d['gate_neg_updates']}) "
        f"beta={d['beta']:+.2f} ret_sid={d['top1_id']} ret_tok={d['retrieved_tok']!r} "
        f"status={status} ep={d['top1_episode_id']}(iso={d['isolated_episode_id']}) n_ret={d['n_ret']}{vp_s}"
    )


def ingest_fact_episode(
    sess: HFAdaptorSession,
    sub: str,
    rel: str,
    val: str,
    use_episode: bool = True,
    verbose: bool = True,
) -> list[int]:
    """
    Ingest one bounded fact sentence (`Note: {sub} {rel} {val}.`) cleanly:
      - Advances episode_id & clears dangling pending_write / EMA tail before the fact.
      - Steps ALL tokens including trailing '.' so the full contiguous Pre-RoPE K/V span
        commits cleanly into the INT8 episode store (zero Swiss-cheese gaps!).
    """
    tok = sess.tokenizer
    ep = sess.new_episode(reset_ema=True, reset_stm=False) if use_episode else 0
    pf_ids = tok.encode(f"Note: {sub} {rel}", add_special_tokens=False)
    ids = tok.encode(f"Note: {sub} {rel} {val}.", add_special_tokens=False)
    eh, rh = fnv1a_32(sub), fnv1a_32(rel)
    p_len = len(pf_ids)
    before_slots = sess.core.stats()["n_slots"]
    for j in range(len(ids)):
        tgt = ids[j + 1] if (j + 1 < len(ids)) else None
        is_val_trigger = (j == p_len - 1)
        sess.step(
            ids[j],
            target_id=tgt,
            learn=(tgt is not None),
            adapt_enabled=True,
            entity_hash=eh if is_val_trigger else 0,
            rel_hash=rh if is_val_trigger else 0,
            probe_when_closed=True,
            probe_beta=3.0,
        )
    sess.finalize_episode()
    sess.pending_write = None
    after_slots = sess.core.stats()["n_slots"]
    new_sids = list(range(before_slots, after_slots))
    if verbose:
        toks_written = []
        for sid in new_sids:
            info = sess.core.slot_info(sid)
            if info:
                tstr = tok.decode([info["tok_id"]]) if info["tok_id"] else ""
                toks_written.append(f"#{sid}:{tstr!r}(ep={info['episode_id']})")
        print(f"    [write ep={ep}] 'Note: {sub} {rel} {val}.' -> wrote {len(new_sids)} slots: {', '.join(toks_written)}")
    return new_sids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--w-stm", type=int, default=256)
    ap.add_argument("--top-k", type=int, default=12)
    ap.add_argument("--stream-gap", type=int, default=1024, help="Distractor tokens pushing facts past W_stm")
    ap.add_argument("--taps", default="", help="Optional comma-separated tapped layers (default: all layers in vprefix mode)")
    ap.add_argument("--n-auto-taps", type=int, default=0, help="0 = auto 90%%-mass induction selection (for --vprefix 0)")
    ap.add_argument("--vprefix", type=int, default=1, help="1 = All-Layer Non-Destructive VPrefix-Replay (default), 0 = legacy v3 partial-layer")
    ap.add_argument("--int8", type=int, default=1, help="1 = Symmetric INT8 episode KV (default), 0 = full BF16/FP32")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--episode-isolate", type=int, default=1, help="1 = hard episode_id isolation (default), 0 = off")
    ap.add_argument("--verbose", type=int, default=1, help="1 = print per-query GateTM/VetoTM/slot diagnostics")
    ap.add_argument("--snapshot", default="", help="Optional .adt1 snapshot path to save (+ .epkv in vprefix mode)")
    args = ap.parse_args()

    taps = [int(x) for x in args.taps.split(",") if x.strip()] if args.taps else None
    n_auto = None if args.n_auto_taps <= 0 else args.n_auto_taps
    use_vp = bool(args.vprefix)
    use_q8 = bool(args.int8)
    print(f"[Adaptor-TM HF] Loading 100% frozen backbone: {args.model} (device={args.device}, dtype={args.dtype}, W_stm={args.w_stm}, vprefix={use_vp}, int8={use_q8}) ...")
    sess = HFAdaptorSession(
        args.model, w_stm=args.w_stm, top_k=args.top_k, device=args.device, dtype=args.dtype,
        tapped_layers=taps, n_auto_taps=n_auto,
        vprefix_mode=use_vp, quant_int8=use_q8, vprefix_beta=0.0,
    )
    tok = sess.tokenizer
    sess.core.set_episode_isolation(bool(args.episode_isolate))
    layer_desc = f"ALL ({len(sess.tapped_layers)}/{sess.n_layers}) VPrefix-{'INT8' if use_q8 else 'BF16'}" if use_vp else f"{len(sess.tapped_layers)}/{sess.n_layers}: {sess.tapped_layers}"
    print(
        f"  Loaded on {sess.device} ({sess.dtype}) | Layers: {layer_desc} "
        f"(addr_layer={sess.addr_layer}, center={sess.center_addr}) | index_kv_bytes={0 if use_vp else sess.quantizer.slot_bytes} B | "
        f"tau_w={sess.recommended_tau_write:.2f} tau_f={sess.recommended_tau_filler:.2f} "
        f"gate_pop={sess.recommended_gate_open_pop} pk={sess.recommended_gate_peak_floor} | episode_isolate={bool(args.episode_isolate)}"
    )

    sess.core.configure(
        learn_gate=1, learn_route=1, veto_enabled=1,
        static_beta=3.0, min_pop=12, tau_write=sess.recommended_tau_write,
        conflict_pop=48, conflict_harm=0.5, session_id=1,
    )

    # Session 1 (April): stream initial facts in isolated episodes + long filler past W_stm
    print("\n[Session 1 — April] Streaming initial facts + filler past W_stm ...")
    t0 = time.perf_counter()
    for s, r, old_v, _ in DEMO_FACTS:
        ingest_fact_episode(sess, s, r, old_v, use_episode=bool(args.episode_isolate), verbose=bool(args.verbose))

    sess.core.set_episode(0)
    sess._h_ema = None
    filler_ids = tok.encode(FILLER_PARAGRAPH * max(1, args.stream_gap // 32), add_special_tokens=False)[: args.stream_gap]
    sess.prefill_tokens(filler_ids, chunk_size=(16 if use_vp else 64), write_surprise=True, tau_write=sess.recommended_tau_filler)
    kv_note = f" | episodes={len(sess.episodes)} ep_kv={sess.ep_store_mib():.1f} MiB" if use_vp else ""
    print(f"  Ingested {len(filler_ids)} filler tokens in {time.perf_counter() - t0:.1f}s{kv_note} | stats={sess.core.stats()}")

    # Query after facts scrolled completely out of W_stm!
    print("\n[Check 1 — After W_stm Flush] Querying April facts from Adaptor-TM ...")
    for s, r, old_v, _ in DEMO_FACTS:
        prompt = f"Recall: {s} {r}"
        g_base = sess.generate(prompt, max_new_tokens=10, adapt_enabled=False).strip()
        g_ad = sess.generate(prompt, max_new_tokens=10, adapt_enabled=True).strip()
        print(f"  {prompt!r} (target={old_v!r})")
        print(f"    Base   : {g_base!r}")
        print(f"    Adaptor: {g_ad!r}")
        if args.verbose:
            print(f"    Diag   : {fmt_diag(sess.last_gen_diag)}")

    # Session 2 (December): stream superseding fact reversals -> VetoTM retracts April slots!
    print("\n[Session 2 — December] Streaming superseding updates (VetoTM retraction) ...")
    sess.core.set_session(2)
    sess.reset_stm()
    for s, r, _old_v, new_v in DEMO_FACTS:
        ingest_fact_episode(sess, s, r, new_v, use_episode=bool(args.episode_isolate), verbose=bool(args.verbose))

    print("\n[Check 2 — After December Reversals] Verifying 0% stale poisoning ...")
    for s, r, old_v, new_v in DEMO_FACTS:
        prompt = f"Recall: {s} {r}"
        g_ad = sess.generate(prompt, max_new_tokens=10, adapt_enabled=True).strip()
        print(f"  {prompt!r} -> Adaptor: {g_ad!r}  (new={new_v!r}, retracted_stale={old_v!r})")
        if args.verbose:
            print(f"    Diag   : {fmt_diag(sess.last_gen_diag)}")

    if args.snapshot:
        ok = sess.save_snapshot(Path(args.snapshot))
        print(f"\nSaved Adaptor-TM snapshot -> {args.snapshot} (ok={ok}, ep_kv_mib={sess.ep_store_mib():.1f})")
    print("Final Adaptor-TM stats:", sess.core.stats())


if __name__ == "__main__":
    main()
