#!/usr/bin/env python3
"""
chat_adlib.py — Adaptor-TM v5.3 Interactive Glass-Box Terminal REPL

Chat live with any 100%-frozen HuggingFace `-Instruct` model (`Qwen2.5-7B-Instruct`,
`1.5B-Instruct`, `0.5B-Instruct`) backed by a persistent, model-portable `.adlib`
document & episodic memory library controlled by strictly 0-FP C99 Tsetlin gates.

Features:
  - Drop in real PDFs, Markdown, text, or source code (`/ingest <path> [--role eng]`).
  - Record live memories (`/remember <note>`) & schema-free updates (`/update <note>`)
    that automatically retract contradicted earlier memories via neural `VetoTM`.
  - Switch live C99 caller roles (`/role public|eng|ops|finance|admin`) & tenants (`/tenant N`)
    to watch unauthorized documents disappear inside the C99 inner loop before scoring.
  - Inspect live Glass-Box telemetry on every reply (`GateTM` pop/peak/margin, C99 lookup us,
    TTFT ms, `HOT_KV`/`LAZY_KV` promotion, exact page/section citations, and Top-6 `/trace`).

Usage:
  python3 chat_adlib.py --model Qwen/Qwen2.5-7B-Instruct --dtype bfloat16 --db my_notes.adlib --sample
  python3 chat_adlib.py --model Qwen/Qwen2.5-0.5B-Instruct --db demo.adlib --sample
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from backbone_hooks import HFAdaptorSession, weight_checksum
from bench_rag_showdown import _resolve_device_dtype
from doc_ingest import iter_ingestible_paths
from doc_library import (
    ROLE_ADMIN,
    ROLE_ENG,
    ROLE_FINANCE,
    ROLE_OPS,
    ROLE_PUBLIC,
    AdaptorDocLibrary,
    LibraryAnswer,
    format_role_mask,
    parse_role_mask,
)


DEFAULT_SYSTEM_PROMPT = (
    "You are a concise, accurate personal and technical assistant. "
    "Answer clearly and directly using the reference notes when provided. "
    "If reference notes are not provided, answer naturally from your own knowledge."
)

SAMPLE_DOCS_DIR = Path(__file__).resolve().parent / "sample_docs"
SAMPLE_ACL_SPEC: list[tuple[str, int, int]] = [
    ("architecture_april.md", 1, ROLE_PUBLIC),
    ("team_directory.md", 1, ROLE_PUBLIC),
    ("security_runbook.md", 1, ROLE_ENG | ROLE_OPS),
    ("finance_q4_confidential.md", 1, ROLE_FINANCE),
]


def _c(code: str, txt: str, use_color: bool = True) -> str:
    return f"\033[{code}m{txt}\033[0m" if use_color else txt


def load_sample_workspace(lib: AdaptorDocLibrary, eager_kv: bool = False) -> list[dict[str, Any]]:
    """Ingest the 4 bundled sample docs with realistic ACL roles into `lib`."""
    results: list[dict[str, Any]] = []
    lib.set_session(1)
    for fname, tid, acl in SAMPLE_ACL_SPEC:
        p = SAMPLE_DOCS_DIR / fname
        if p.exists():
            res = lib.ingest_file(
                file_path=p,
                tenant_id=tid,
                acl_mask=acl,
                replace_existing=True,
                eager_kv=eager_kv,
                auto_retract=False,
            )
            results.append(res)
    return results


def _print_banner(lib: AdaptorDocLibrary, open_info: dict[str, Any], tenant_id: int, role_mask: int, color: bool) -> None:
    st = lib.library_stats()
    bar = "=" * 84
    print(_c("1;36", bar, color))
    print(_c("1;37", f"  Adaptor-TM v5.3 Glass-Box REPL  |  {st['model_id']} ({st['device']} {st['dtype']})", color))
    print(f"  Frozen SHA-256: {st['model_sha256'][:16]}  |  0-FP C99 Core  |  DB: {st['db_path']} ({open_info.get('mode', 'OPEN')})")
    print(f"  Caller: tenant={tenant_id} role={format_role_mask(role_mask)}  |  "
          f"Docs={st['docs_active']} Chunks={st['chunks_active']} Slots={st['c99_active_slots']}  |  "
          f"HotKV={st['hot_kv_mib']:.1f}/{st['max_kv_mib']:.0f} MiB  |  Session={st['session_id']}")
    print("  Commands: /ingest <path> [--role eng]  /remember <text>  /update <text>  /sample")
    print("            /docs  /retract <doc_id|ep:id>  /role <roles>  /tenant <id>  /trace")
    print("            /gate on|off  /compare on|off  /stats  /save  /reset-chat  /quit")
    print(_c("1;36", bar, color))


def _print_answer(la: LibraryAnswer, open_pop: int, peak_floor: int, color: bool, base_ans: str | None = None) -> None:
    print(f"\n{_c('1;37', 'Assistant>', color)} {la.answer}")
    if base_ans is not None:
        print(f"{_c('2;37', 'BaseOnly >', color)} {base_ans}")

    if la.gate_open:
        gate_tag = _c("1;32", "GateTM: OPEN", color)
        cache_tag = "HOT_KV" if la.cache_hits > 0 and la.cache_misses == 0 else (
            "LAZY->HOT" if la.cache_misses > 0 else "KV"
        )
        hud = (
            f"  [{gate_tag} | pop1={la.top1_pop}/64 peak={la.peak} margin={la.margin} "
            f"(th={open_pop}/{peak_floor}) | C99={la.c99_query_us:.1f}us | "
            f"TTFT={la.ttft_ms:.1f}ms | {la.mounted_kv_toks} KV tok ({cache_tag})]"
        )
    else:
        gate_tag = _c("1;34", "GateTM: SILENT (+0.0000 drift)", color)
        hud = (
            f"  [{gate_tag} | pop1={la.top1_pop}/64 peak={la.peak} margin={la.margin} "
            f"(th={open_pop}/{peak_floor}) | C99={la.c99_query_us:.1f}us | TTFT={la.ttft_ms:.1f}ms]"
        )
    print(hud)

    for c in la.citations:
        tag = _c("32", f"  cite {c.format_short()}", color)
        print(f"{tag} (ep#{c.episode_id}, pop={c.pop}, {c.cache_source}) -> {c.quote[:120]}")


def _print_trace(la: LibraryAnswer | None, color: bool) -> None:
    if la is None:
        print("  No queries yet.")
        return
    print(_c("1;36", f"\n--- Glass-Box C99 Shortlist Trace for: {la.question!r} ---", color))
    print(f"  Query stems (Band-1): {la.query_stems or []}")
    print(f"  GateTM: {'OPEN' if la.gate_open else 'SILENT'} | top1_pop={la.top1_pop} peak={la.peak} margin={la.margin} | C99={la.c99_query_us:.1f}us")
    cands = la.candidates or []
    if not cands:
        print("  (No active authorized candidates passed C99 min_pop / ACL filter.)")
        return
    for i, c in enumerate(cands, start=1):
        flag = _c("1;32", "MOUNTED", color) if c["mounted"] else _c("2", "CAND   ", color)
        sec = f" §{c['section']}" if c["section"] else ""
        print(f"  #{i} [{flag}] pop={c['pop']:2d}/64 score={c['score']:4d} {c['cache_state']:6s} "
              f"ep#{c['episode_id']} [{c['title']}, p.{c['page_num']}{sec}] ({c['acl_label']}) :: {c['quote'][:95]}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Adaptor-TM v5.3 Interactive Glass-Box Terminal REPL")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct", help="Frozen HF Instruct model ID")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--db", default="studio_workspace.adlib", help="Portable SQLite .adlib path (or :memory:)")
    ap.add_argument("--max-kv-mib", type=float, default=256.0, help="Bounded LRU hot INT8 KV slab cap (MiB)")
    ap.add_argument("--tenant", type=int, default=1, help="Active caller tenant ID")
    ap.add_argument("--role", default="eng,ops", help="Initial caller role mask (public|eng|ops|finance|hr|legal|exec|admin)")
    ap.add_argument("--ingest", action="append", default=[], help="File or directory to ingest at startup (repeatable)")
    ap.add_argument("--sample", action="store_true", help="Load bundled 4-doc sample workspace if library is empty")
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--no-color", action="store_true")
    args = ap.parse_args()

    use_color = (not args.no_color) and sys.stdout.isatty()
    torch.set_num_threads(args.threads)
    dev, dt = _resolve_device_dtype(args.device, args.dtype)

    print(f"[chat_adlib] Loading 100% frozen {args.model} (device={dev}, dtype={dt}) ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dt).to(dev)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dt).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    sha = weight_checksum(model)
    setattr(model, "_adaptor_v5_sha256", sha)

    sess = HFAdaptorSession(
        args.model, w_stm=256, top_k=12, vprefix_mode=True, quant_int8=True,
        pretrained_model=model, pretrained_tokenizer=tok,
    )
    if args.db == ":memory:":
        lib = AdaptorDocLibrary(sess, db_path=":memory:", max_kv_mib=args.max_kv_mib, model_sha256=sha)
        open_info = {"mode": "IN_MEMORY"}
    else:
        lib, open_info = AdaptorDocLibrary.open_portable(
            sess, db_path=args.db, max_kv_mib=args.max_kv_mib, eager_kv_on_migrate=False,
        )

    tenant_id = int(args.tenant)
    role_mask = parse_role_mask(args.role)
    respect_gate = True
    compare_base = False
    history: list[tuple[str, str]] = []
    last_answer: LibraryAnswer | None = None
    mem_doc_id: int | None = None

    if args.sample and lib.library_stats()["chunks_active"] == 0:
        res_list = load_sample_workspace(lib, eager_kv=False)
        print(f"  [sample] Loaded {len(res_list)} sample documents into {args.db}.", flush=True)

    for path_s in args.ingest:
        for fpath in iter_ingestible_paths(path_s):
            res = lib.ingest_file(fpath, tenant_id=tenant_id, acl_mask=ROLE_PUBLIC, replace_existing=True, eager_kv=False)
            if res.get("ok"):
                print(f"  [ingest] {res['title']} -> {res['chunks_ingested']} chunks ({res['parser']}, {res['elapsed_ms']}ms)", flush=True)

    _print_banner(lib, open_info, tenant_id, role_mask, use_color)

    def _ensure_mem_doc(acl: int) -> int:
        nonlocal mem_doc_id
        if mem_doc_id is not None:
            return mem_doc_id
        row = lib.conn.execute(
            "SELECT doc_id FROM docs WHERE source_uri = 'memory/live_notes.md' AND tenant_id = ? AND status = 'ACTIVE'",
            (tenant_id,),
        ).fetchone()
        if row is not None:
            mem_doc_id = int(row["doc_id"])
            return mem_doc_id
        mem_doc_id = lib.register_document("memory/live_notes.md", "live_notes.md", tenant_id=tenant_id, acl_mask=acl)
        return mem_doc_id

    try:
        while True:
            try:
                raw = input(f"\n{_c('1;33', 'You>', color=use_color)} " if use_color else "\nYou> ")
            except EOFError:
                print()
                break
            line = raw.strip()
            if not line:
                continue

            if line.startswith("/"):
                parts = line.split(None, 1)
                cmd = parts[0].lower()
                rest = parts[1].strip() if len(parts) > 1 else ""

                if cmd in ("/quit", "/exit", "/q"):
                    break
                if cmd == "/help":
                    _print_banner(lib, open_info, tenant_id, role_mask, use_color)
                    continue
                if cmd == "/sample":
                    res_list = load_sample_workspace(lib, eager_kv=False)
                    print(f"  Loaded {len(res_list)} sample documents (architecture_april.md [PUBLIC], "
                          "team_directory.md [PUBLIC], security_runbook.md [ENG+OPS], finance_q4_confidential.md [FINANCE]).")
                    continue
                if cmd == "/reset-chat":
                    history.clear()
                    print("  Cleared short-term chat history (long-term .adlib memory untouched).")
                    continue
                if cmd == "/trace":
                    _print_trace(last_answer, use_color)
                    continue
                if cmd == "/stats":
                    st = lib.library_stats()
                    print(f"  Model: {st['model_id']} (sha256={st['model_sha256'][:16]}, 100% FROZEN)")
                    print(f"  Docs={st['docs_active']} | Chunks: {st['chunks_active']} active, {st['chunks_retracted']} retracted | Session={st['session_id']}")
                    print(f"  0-FP C99 Arena: {st['c99_active_slots']}/{st['c99_slots']} slots | KeyIdx={st['c99_key_index_kib']} KiB | "
                          f"LSH={'ON' if st['c99_lsh_active'] else 'SCAN'} | AvgQuery={st['c99_avg_query_us']} us")
                    print(f"  LRU Hot INT8 KV: {st['hot_kv_mib']}/{st['max_kv_mib']} MiB ({st['hot_kv_episodes']} eps, "
                          f"hits={st['hot_kv_hits']}, misses={st['cold_kv_misses']}, hit_rate={st['cache_hit_pct']}%, evictions={st['lru_evictions']})")
                    continue
                if cmd == "/docs":
                    docs = lib.list_documents_with_chunks()
                    if not docs:
                        print("  (Library is empty. Use /sample, /ingest <file>, or /remember <note>.)")
                    for d in docs:
                        print(f"  [doc#{d['doc_id']}] {d['title']} | {d['status']} | tenant={d['tenant_id']} acl={d['acl_label']} | "
                              f"chunks={d['n_active']} active / {d['n_retracted']} retracted | hotKV={d['n_hot_kv']}")
                        for ch in d["chunks"][:6]:
                            hot = "HOT " if ch["in_hot_kv"] else "COLD"
                            sup = f" -> ep#{ch['superseded_by']}" if ch["superseded_by"] else ""
                            print(f"      ep#{ch['episode_id']} p.{ch['page_num']} §{ch['section']} [{ch['status']}{sup}] {hot} :: {ch['preview'][:85]}")
                    continue
                if cmd == "/role":
                    if not rest:
                        print(f"  Current role: {format_role_mask(role_mask)}")
                    else:
                        try:
                            role_mask = parse_role_mask(rest)
                            history.clear()
                            print(f"  Caller role switched -> {format_role_mask(role_mask)} (enforced in 0-FP C99 inner loop; short-term chat context reset)")
                        except ValueError as e:
                            print(f"  [error] {e}")
                    continue
                if cmd == "/tenant":
                    if not rest:
                        print(f"  Current tenant: {tenant_id}")
                    else:
                        tenant_id = int(rest)
                        history.clear()
                        print(f"  Caller tenant switched -> {tenant_id} (short-term chat context reset)")
                    continue
                if cmd == "/gate":
                    if rest.lower() in ("on", "1", "true"):
                        respect_gate = True
                    elif rest.lower() in ("off", "0", "false"):
                        respect_gate = False
                    print(f"  GateTM restraint: {'ON' if respect_gate else 'OFF (always-open comparison)'}")
                    continue
                if cmd == "/compare":
                    if rest.lower() in ("on", "1", "true"):
                        compare_base = True
                    elif rest.lower() in ("off", "0", "false"):
                        compare_base = False
                    else:
                        compare_base = not compare_base
                    print(f"  Frozen Base A/B comparison: {'ON' if compare_base else 'OFF'}")
                    continue
                if cmd == "/session":
                    if rest and rest.isdigit():
                        lib.set_session(int(rest))
                    else:
                        lib.set_session(lib._cur_session_id + 1)
                    print(f"  Active session epoch -> {lib._cur_session_id}")
                    continue
                if cmd == "/save":
                    if args.db == ":memory:":
                        print("  [info] Running in :memory: mode; pass --db file.adlib to persist on disk.")
                    else:
                        sv = lib.save_index_and_cache(args.db)
                        print(f"  Saved 0-FP C99 index + hot KV cache: {sv}")
                    continue
                if cmd == "/retract":
                    if rest.startswith("ep:"):
                        eid = int(rest[3:])
                        n_s = lib.retract_episode(eid)
                        history.clear()
                        print(f"  Retracted episode #{eid} ({n_s} C99 slots deactivated).")
                    elif rest.isdigit():
                        did = int(rest)
                        n_s = lib.retract_document(did)
                        history.clear()
                        print(f"  Retracted doc #{did} ({n_s} C99 slots deactivated).")
                    else:
                        print("  Usage: /retract <doc_id>  or  /retract ep:<episode_id>")
                    continue
                if cmd in ("/remember", "/update"):
                    if not rest:
                        print(f"  Usage: {cmd} <fact or update statement>")
                        continue
                    is_upd = (cmd == "/update")
                    if is_upd:
                        lib.set_session(lib._cur_session_id + 1)
                    did = _ensure_mem_doc(ROLE_PUBLIC)
                    pg = lib._query_max_id("chunks", "page_num") + 1
                    info = lib.ingest_chunk(
                        rest, doc_id=did, page_num=pg,
                        section=("update" if is_upd else "note"),
                        tenant_id=tenant_id, acl_mask=ROLE_PUBLIC,
                        eager_kv=False, auto_retract=is_upd, index_sentences=True,
                    )
                    retracted = info["retracted_episodes"]
                    if retracted:
                        history.clear()
                        print(_c("1;31", f"  [VetoTM] Auto-retracted {len(retracted)} contradicted earlier episode(s): {retracted}", use_color))
                    print(f"  Stored ep#{info['episode_id']} (session={lib._cur_session_id}, slots={info['slots_written']}).")
                    continue
                if cmd == "/ingest":
                    if not rest:
                        print("  Usage: /ingest <file_or_dir> [--role public|eng|ops|finance|admin] [--tenant N] [--update]")
                        continue
                    toks = shlex.split(rest)
                    target = toks[0]
                    acl_i = ROLE_PUBLIC
                    tid_i = tenant_id
                    auto_ret = False
                    i = 1
                    while i < len(toks):
                        if toks[i] == "--role" and i + 1 < len(toks):
                            acl_i = parse_role_mask(toks[i + 1])
                            i += 2
                        elif toks[i] == "--tenant" and i + 1 < len(toks):
                            tid_i = int(toks[i + 1])
                            i += 2
                        elif toks[i] == "--update":
                            auto_ret = True
                            lib.set_session(lib._cur_session_id + 1)
                            i += 1
                        else:
                            i += 1
                    paths = list(iter_ingestible_paths(target))
                    if not paths:
                        print(f"  [error] No supported files found at {target!r}")
                        continue
                    for fp in paths:
                        res = lib.ingest_file(
                            fp, tenant_id=tid_i, acl_mask=acl_i, replace_existing=True,
                            eager_kv=False, auto_retract=auto_ret,
                        )
                        if res.get("ok"):
                            print(f"  Ingested {res['title']} ({res['parser']}): {res['chunks_ingested']} chunks, "
                                  f"{res['slots_written']} C99 slots, acl={res['acl_label']}, {res['elapsed_ms']}ms")
                            if res["retracted_episodes"]:
                                print(_c("1;31", f"  [VetoTM] Auto-retracted episodes: {res['retracted_episodes']}", use_color))
                        else:
                            print(f"  [warn] {res.get('error')}")
                    continue

                print(f"  Unknown command: {cmd}. Type /help for commands.")
                continue

            # Regular chat query -> Mode-C Split-System ChatML VPrefix-Replay
            la = lib.query_chat_instruct(
                line,
                system_prompt=DEFAULT_SYSTEM_PROMPT,
                tenant_id=tenant_id,
                user_role_mask=role_mask,
                enforce_acl=True,
                max_episodes=2,
                max_new_tokens=args.max_new_tokens,
                stop_strings=(),
                respect_gate=respect_gate,
                history_turns=history[-3:] if history else None,
            )
            base_ans = None
            if compare_base:
                clean_p = (
                    f"<|im_start|>system\n{DEFAULT_SYSTEM_PROMPT}<|im_end|>\n"
                    f"<|im_start|>user\n{line}<|im_end|>\n<|im_start|>assistant\n"
                )
                b_txt, _ = sess.generate_over_episodes(clean_p, ep_kvs_list=None, max_new_tokens=args.max_new_tokens, stop_strings=())
                base_ans = b_txt.strip()

            _print_answer(la, lib.open_pop, lib.peak_floor, use_color, base_ans=base_ans)
            last_answer = la
            history.append((line, la.answer))
    finally:
        if args.db != ":memory:":
            try:
                lib.save_index_and_cache(args.db)
                print(f"[chat_adlib] Saved snapshot beside {args.db}.")
            except Exception as e:
                print(f"[chat_adlib] Warning saving snapshot: {e}")
        lib.close()
        sess.core.close()


if __name__ == "__main__":
    main()
