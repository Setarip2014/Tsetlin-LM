#!/usr/bin/env python3
"""
llm_bridge.py — Drop-In Persistent Memory, Defeasible Blackboard & HardVetoTM Harness
                for ANY OpenAI-Compatible / Ollama / MLX / llama.cpp LLM (Qwen, Muse, Frontier).

Examples on MacBook M5 Pro (or Desktop):
  # With Ollama (e.g. Qwen2.5 or Qwen3):
  python3 llm_bridge.py --base-url http://localhost:11434/v1 --model qwen2.5:7b --snapshot my_memory.mem1

  # With mlx_lm.server or llama-server:
  python3 llm_bridge.py --base-url http://localhost:8080/v1 --model local-model --snapshot my_memory.mem1

  # Run as an HTTP memory microservice (FastAPI) for any agent / MCP / IDE harness:
  python3 llm_bridge.py --http-port 8765 --snapshot my_memory.mem1
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

from memd_client import MemDaemonClient

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def call_openai_chat(
    base_url: str,
    model: str,
    messages: list[dict],
    api_key: str = "local",
    temperature: float = 0.6,
    max_tokens: int = 512,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()


def run_chat_repl(args: argparse.Namespace, mem: MemDaemonClient) -> None:
    turn_id = mem.stats().get("ep_active", 0) + mem.stats().get("ep_retracted", 0)
    recent_window: list[dict] = []

    print("=" * 78)
    print(f"  Play A: Tsetlin Persistent Memory + HardVetoTM Harness  |  Model: {args.model}")
    print(f"  Daemon: {mem.ready_info}")
    print("  Commands: /state  /history [entity]  /stats  /save  /reset  /quit")
    print("=" * 78)

    while True:
        try:
            user_msg = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_msg:
            continue
        if user_msg in ("/quit", "/exit"):
            break
        if user_msg == "/state":
            act, der = mem.state()
            print(f"  [Blackboard] {len(act)} active facts, {len(der)} derived facts:")
            for f in act:
                print(f"    ACTIVE  (t{f['turn']}): {f['subj']} | {f['rel']} | {f['obj']}")
            for d in der:
                print(f"    DERIVED ({d['hops']}h via {d['via']}): {d['subj']} | {d['rel']} | {d['obj']}")
            continue
        if user_msg.startswith("/history"):
            ent = user_msg[8:].strip()
            for r in mem.history(ent):
                sup = f" -> superseded by #{r['superseded_by']}" if r["superseded_by"] >= 0 else ""
                print(f"    [{r['status']:9s}] #{r['id']} (t{r['turn']}): {r['subj']} | {r['rel']} | {r['obj']}{sup}")
            continue
        if user_msg == "/stats":
            print(f"  [stats] {mem.stats()}")
            continue
        if user_msg == "/save":
            if args.snapshot:
                ok = mem.save(args.snapshot)
                print(f"  [save] {args.snapshot}: {'OK' if ok else 'FAILED'}")
            else:
                print("  [save] Pass --snapshot <path.mem1> to enable disk persistence.")
            continue
        if user_msg == "/reset":
            mem.reset()
            recent_window.clear()
            print("  [reset] Cleared all episodic memory and Blackboard state.")
            continue

        turn_id += 1
        ing = mem.ingest(user_msg, turn_id=turn_id, role="user")
        qr = mem.query(user_msg, topk=5)
        mem_block = qr.format_prompt_block()

        sys_prompt = (
            "You are a concise, accurate assistant paired with a Tsetlin Defeasible Memory Daemon.\n"
            "Treat [ACTIVE VERIFIED STATE] as ground truth; superseded facts have already been retracted.\n"
        )
        if mem_block:
            sys_prompt += "\n" + mem_block

        messages = [{"role": "system", "content": sys_prompt}] + recent_window[-6:] + [{"role": "user", "content": user_msg}]

        try:
            reply = call_openai_chat(args.base_url, args.model, messages, api_key=args.api_key)
        except Exception as e:
            print(f"  [LLM error] Could not reach {args.base_url}: {e}")
            continue

        # Stream-check LLM reply sentence-by-sentence through HardVetoTM!
        mem.veto_reset()
        vetoes = []
        for sent in SENT_SPLIT.split(reply):
            sent = sent.strip()
            if not sent:
                continue
            vr = mem.veto_check(sent)
            if vr.vetoed:
                vetoes.append((sent, vr))

        if vetoes and args.auto_repair:
            # One clean repair pass armed with the exact unbribable HardVetoTM clause!
            hints = "\n".join(f"- VETO ({v.reason}): {v.detail} -> {v.fix}" for _, v in vetoes)
            print(f"  [HardVetoTM INTERVENED in {vetoes[0][1].us} us] {vetoes[0][1].reason}: {vetoes[0][1].detail}")
            repair_msgs = messages + [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": f"[SYSTEM HARD-VETO CORRECTION]\n{hints}\nRewrite your previous answer concisely obeying every active truth."},
            ]
            try:
                reply = call_openai_chat(args.base_url, args.model, repair_msgs, api_key=args.api_key, temperature=0.2)
            except Exception:
                pass
        elif vetoes:
            for _, v in vetoes:
                print(f"  [HardVetoTM WARNING ({v.us} us)] {v.reason}: {v.detail} | Fix: {v.fix}")

        mem.veto_commit(reply)
        print(f"\nAssistant> {reply}")
        print(f"  [memd: query={qr.us} us | bb={len(qr.bb_facts)}+{len(qr.bb_derived)}d | eps={len(qr.episodes)} | retr={ing.get('retracted', 0)}]")

        recent_window.append({"role": "user", "content": user_msg})
        recent_window.append({"role": "assistant", "content": reply})
        if args.snapshot:
            mem.save(args.snapshot)


def run_http_server(args: argparse.Namespace, mem: MemDaemonClient) -> None:
    from fastapi import FastAPI
    from pydantic import BaseModel
    import uvicorn

    app = FastAPI(title="Tsetlin Play A — Persistent Episodic Memory & HardVetoTM Daemon")

    class IngestReq(BaseModel):
        text: str
        turn_id: int = 0
        role: str = "user"

    class AssertReq(BaseModel):
        subj: str
        rel: str
        obj: str
        turn_id: int = 0
        functional: bool = True

    class QueryReq(BaseModel):
        question: str
        topk: int = 5

    class VetoReq(BaseModel):
        sentence: str
        reset: bool = False

    @app.post("/ingest")
    def api_ingest(req: IngestReq):
        res = mem.ingest(req.text, turn_id=req.turn_id, role=req.role)
        if args.snapshot:
            mem.save(args.snapshot)
        return res

    @app.post("/assert")
    def api_assert(req: AssertReq):
        res = mem.assert_fact(req.subj, req.rel, req.obj, turn_id=req.turn_id, functional=req.functional)
        if args.snapshot:
            mem.save(args.snapshot)
        return res

    @app.post("/query")
    def api_query(req: QueryReq):
        qr = mem.query(req.question, topk=req.topk)
        return {
            "us": qr.us,
            "bb_facts": qr.bb_facts,
            "bb_derived": qr.bb_derived,
            "episodes": qr.episodes,
            "prompt_block": qr.format_prompt_block(),
        }

    @app.post("/veto")
    def api_veto(req: VetoReq):
        if req.reset:
            mem.veto_reset()
        vr = mem.veto_check(req.sentence)
        return vr.__dict__

    @app.get("/state")
    def api_state():
        act, der = mem.state()
        return {"active": act, "derived": der, "stats": mem.stats()}

    @app.get("/history")
    def api_history(entity: str = ""):
        return {"entity": entity, "history": mem.history(entity)}

    uvicorn.run(app, host="127.0.0.1", port=args.http_port)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"))
    ap.add_argument("--model", default=os.environ.get("LLM_MODEL", "qwen2.5:7b"))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "local"))
    ap.add_argument("--codebook", default=None, help="Optional cb_120m_m1024_w0_a1.bin Reflective SimHash codebook")
    ap.add_argument("--vocab", default=None, help="Matching vocab.txt for codebook")
    ap.add_argument("--snapshot", default=None, help="Persistent .mem1 snapshot file")
    ap.add_argument("--auto-repair", type=int, default=1)
    ap.add_argument("--http-port", type=int, default=0, help="If >0, start FastAPI HTTP daemon instead of CLI chat")
    args = ap.parse_args()

    mem = MemDaemonClient(codebook=args.codebook, vocab=args.vocab, snapshot=args.snapshot)
    try:
        if args.http_port > 0:
            run_http_server(args, mem)
        else:
            run_chat_repl(args, mem)
    finally:
        mem.close()


if __name__ == "__main__":
    main()
