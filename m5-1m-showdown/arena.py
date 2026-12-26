#!/usr/bin/env python3
"""
arena.py — Side-by-Side Live Chat, Live /teach Continual Learning & Showdown Report Generator
           for 1M Tsetlin (0-FP, comp_tm_chat) vs. 1M Modern Transformer (PyTorch MPS/CPU).

Modes:
  Interactive chat REPL:
    python3 arena.py

  Generate Markdown scoreboard + 6-prompt side-by-side transcript (non-interactive):
    python3 arena.py --report results/M5_SHOWDOWN_REPORT.md --batch
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import sentencepiece as spm
import torch
import torch.nn.functional as F

from train_tf_1m import ID_ASST, ID_END, ID_UNK, ID_USER, TinyModernTransformer, pick_device

DEFAULT_PROMPTS = [
    "hi",
    "how are you doing today?",
    "what is a fun hobby to try on a rainy weekend?",
    "why is the sky blue?",
    "give me a quick tip for staying focused while studying",
    "tell me a short joke",
]


class TsetlinClient:
    """Persistent subprocess bridge to native C99 comp_tm_chat --serve (0-FP)."""

    def __init__(self, bin_path: str, ckpt_path: str):
        self.proc = subprocess.Popen(
            [bin_path, "--load", ckpt_path, "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None and self.proc.stdin is not None
        ready = self.proc.stdout.readline().strip()
        if not ready.startswith("READY "):
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"comp_tm_chat failed to start: {ready!r}\n{err}")
        parts = ready.split()
        self.params = int(parts[1])
        self.model_bytes = int(parts[2])

    def generate(self, ctx_ids: list[int], max_tok: int, temp: float, topk: int, seed: int) -> tuple[list[int], float]:
        temp_q8 = 0 if temp <= 1e-4 else max(1, int(round(temp * 256.0)))
        id_str = " ".join(str(i) for i in ctx_ids)
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(f"GEN {max_tok} {temp_q8} {topk} {seed} | {id_str}\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline().strip()
        if not resp.startswith("OUT "):
            return [], 0.0
        head, _, tail = resp.partition("|")
        hp = head.split()
        us = int(hp[1])
        out_ids = [int(x) for x in tail.strip().split()] if tail.strip() else []
        return out_ids, us / 1000.0

    def teach(self, seq_ids: list[int], reps: int = 16) -> float:
        id_str = " ".join(str(i) for i in seq_ids)
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(f"TEACH {reps} | {id_str}\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline().strip()
        if resp.startswith("TAUGHT "):
            return int(resp.split()[1]) / 1000.0
        return 0.0

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()


class TransformerClient:
    """In-process PyTorch MPS/CUDA/CPU 1M Transformer with KV-cache & live /teach."""

    def __init__(self, ckpt_path: str, device_req: str = "auto"):
        self.device = pick_device(device_req)
        ck = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        cfg = ck["cfg"]
        self.model = TinyModernTransformer(**cfg).to(self.device)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.params = self.model.count_params()
        self.model_bytes_fp32 = self.params * 4
        self.model_bytes_bf16 = self.params * 2

    @torch.no_grad()
    def generate(self, ctx_ids: list[int], max_tok: int, temp: float, topk: int, seed: int) -> tuple[list[int], float]:
        self.model.eval()
        gen = torch.Generator(device="cpu").manual_seed(seed)
        max_ctx = min(len(ctx_ids), 1024)
        inp = torch.tensor([ctx_ids[-max_ctx:]], dtype=torch.long, device=self.device)

        t0 = time.perf_counter()
        logits, past = self.model(inp, use_cache=True)
        out_ids: list[int] = []
        hist = list(ctx_ids[-max_ctx:])
        gen_start = len(hist)

        for _ in range(max_tok):
            l = logits[0, -1, :].float().cpu()
            l[ID_UNK] = -1e9
            # Match repetition & 3-gram guard fairly
            win = hist[max(gen_start, len(hist) - 48) :]
            for tk in set(win):
                if tk >= 4:
                    cnt = win.count(tk)
                    l[tk] -= 0.38 * cnt
            if len(hist) - gen_start >= 3:
                a, b = hist[-2], hist[-1]
                for p in range(gen_start, len(hist) - 2):
                    if hist[p] == a and hist[p + 1] == b:
                        l[hist[p + 2]] -= 2.8

            if temp <= 1e-4 or topk <= 1:
                nx = int(l.argmax().item())
            else:
                k = min(topk, l.numel())
                vals, idxs = torch.topk(l, k)
                probs = F.softmax(vals / temp, dim=-1)
                pick = int(torch.multinomial(probs, 1, generator=gen).item())
                nx = int(idxs[pick].item())

            if nx in (ID_END, ID_USER) or (nx == ID_ASST and len(out_ids) > 0):
                break
            out_ids.append(nx)
            hist.append(nx)
            nxt = torch.tensor([[nx]], dtype=torch.long, device=self.device)
            logits, past = self.model(nxt, past_kvs=past, use_cache=True)

        if self.device.type == "mps":
            torch.mps.synchronize()
        elif self.device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        return out_ids, ms

    def teach(self, seq_ids: list[int], reps: int = 16, lr: float = 3e-4) -> float:
        if len(seq_ids) < 2:
            return 0.0
        self.model.train()
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        t_seq = torch.tensor([seq_ids], dtype=torch.long, device=self.device)
        x, y = t_seq[:, :-1], t_seq[:, 1:].clone()
        # Train only on assistant answer tokens (exact parity with comp_tm_chat TEACH)
        in_asst = False
        for i in range(x.shape[1]):
            tok = int(x[0, i].item())
            if tok == ID_ASST:
                in_asst = True
            elif tok in (ID_END, ID_USER):
                in_asst = False
            if not in_asst:
                y[0, i] = -100
        t0 = time.perf_counter()
        for _ in range(reps):
            opt.zero_grad(set_to_none=True)
            logits, _ = self.model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            opt.step()
        if self.device.type == "mps":
            torch.mps.synchronize()
        elif self.device.type == "cuda":
            torch.cuda.synchronize()
        self.model.eval()
        return (time.perf_counter() - t0) * 1000.0


def decode_clean(sp: spm.SentencePieceProcessor, ids: list[int]) -> str:
    clean = [i for i in ids if i not in (ID_UNK, ID_USER, ID_ASST, ID_END)]
    return sp.decode(clean).strip()


def encode_turn(sp: spm.SentencePieceProcessor, history: list[tuple[str, str]], user_msg: str) -> list[int]:
    ids: list[int] = [ID_END]
    for u, a in history[-3:]:
        ids.append(ID_USER)
        ids.extend(sp.encode(u.strip(), out_type=int))
        ids.append(ID_ASST)
        ids.extend(sp.encode(a.strip(), out_type=int))
        ids.append(ID_END)
    ids.append(ID_USER)
    ids.extend(sp.encode(user_msg.strip(), out_type=int))
    ids.append(ID_ASST)
    return ids


def print_side_by_side(prompt: str, tm_text: str, tm_ms: float, tm_n: int, tf_text: str, tf_ms: float, tf_n: int, tf_dev: str) -> None:
    tm_tps = (tm_n / max(1e-6, tm_ms / 1000.0)) if tm_n > 0 else 0.0
    tf_tps = (tf_n / max(1e-6, tf_ms / 1000.0)) if tf_n > 0 else 0.0
    print(f"\nYou> {prompt}")
    print("-" * 78)
    print(f"[1M Tsetlin 0-FP | CPU] ({tm_n} tok, {tm_ms:.1f} ms, {tm_tps:,.0f} tok/s)")
    print(textwrap.fill(tm_text or "<empty>", width=76, initial_indent="  ", subsequent_indent="  "))
    print()
    print(f"[1M Transformer  | {tf_dev.upper()}] ({tf_n} tok, {tf_ms:.1f} ms, {tf_tps:,.0f} tok/s)")
    print(textwrap.fill(tf_text or "<empty>", width=76, initial_indent="  ", subsequent_indent="  "))
    print("-" * 78)


def load_json_opt(p: Path) -> dict | None:
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def build_report(results_dir: Path, samples: list[dict], out_path: Path) -> str:
    tm = load_json_opt(results_dir / "tm_1m.json")
    tf = load_json_opt(results_dir / "tf_1m.json")
    tm_lat = load_json_opt(results_dir / "tm_1m_lat.json")
    ctm = load_json_opt(results_dir / "cont_tm_1m.json")
    ctf = load_json_opt(results_dir / "cont_tf_1m.json")

    lines = ["# M5 Pro 1M-Parameter Showdown Report (0-FP Tsetlin vs. Modern Transformer)\n"]

    if tm or tf:
        lines.append("## 1. Held-Out Pure-Chat Quality & Context Extrapolation (`V = 2,048` Lossless BPE)\n")
        lines.append("| Model | Params | Weights | Train Time | `W=256` BPB (PPL) | `W=1024` BPB (PPL) | 4× Extrap Drift |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")

        def fmt_row(label: str, d: dict, sz_str: str) -> str:
            val = d.get("val", {})
            b256 = val.get("W256", {}).get("bpb_x10000", 0) / 10000.0
            t256 = val.get("W256", {}).get("bpt_x10000", 0) / 10000.0
            b1024 = val.get("W1024", {}).get("bpb_x10000", 0) / 10000.0
            t1024 = val.get("W1024", {}).get("bpt_x10000", 0) / 10000.0
            p256 = 2.0 ** t256 if t256 > 0 else 0.0
            p1024 = 2.0 ** t1024 if t1024 > 0 else 0.0
            drift = b1024 - b256
            tms = d.get("train_ms", 0) / 1000.0
            return f"| {label} | {d.get('params', 0):,} | {sz_str} | {tms:.1f}s | **{b256:.4f}** ({p256:.2f}) | **{b1024:.4f}** ({p1024:.2f}) | {drift:+.4f} |"

        if tm:
            mib = tm.get("model_bytes", 0) / 1048576.0
            lines.append(fmt_row("**1M Tsetlin (0-FP)**", tm, f"{mib:.2f} MiB (int16)"))
        if tf:
            fp32 = tf.get("model_bytes_fp32", 0) / 1048576.0
            bf16 = tf.get("model_bytes_bf16", 0) / 1048576.0
            lines.append(fmt_row(f"1M Transformer (`{tf.get('device', 'cpu')}`)", tf, f"{bf16:.2f} / {fp32:.2f} MiB"))
        lines.append("")

    if tm_lat or (tf and tf.get("decode_ns_per_tok")):
        t_dec = tm_lat.get("decode_ns_per_tok", {}) if tm_lat else {}
        f_dec = tf.get("decode_ns_per_tok", {}) if tf else {}
        f_cpu = f_dec.get("cpu_1core_ns", {})
        f_gpu = f_dec.get("mps_ns", f_dec.get("cuda_ns", {}))
        has_walk = any(bool(t_dec.get(wk, {}).get("walk_ns")) for wk in ["W256", "W1024"])

        def fcell(ns):
            if not ns:
                return "—"
            us = ns / 1000.0
            return f"**{us:.1f} µs/t** ({1e6/max(0.01, us):,.0f} tok/s)"

        if has_walk:
            lines.append("## 2. Autoregressive Decode Latency (Incremental KV-Cache vs. 0-FP Tree)\n")
            lines.append("| Context `W` | Tsetlin Tree-Walk (1-Core CPU) | Tsetlin Exact Argmax (1-Core CPU) | Transformer KV (1-Core CPU) | Transformer KV (GPU/MPS) |")
            lines.append("|---|---:|---:|---:|---:|")
            for wk in ["W256", "W1024"]:
                lines.append(f"| `{wk}` | {fcell(t_dec.get(wk, {}).get('walk_ns'))} | {fcell(t_dec.get(wk, {}).get('exact_argmax_ns'))} | {fcell(f_cpu.get(wk))} | {fcell(f_gpu.get(wk))} |")
        else:
            lines.append("## 2. Autoregressive Decode Latency (0-FP Integer vs. PyTorch KV-Cache)\n")
            lines.append("| Context `W` | Tsetlin 0-FP Exact Argmax (1-Core CPU) | Transformer KV (1-Core CPU) | Transformer KV (GPU/MPS) |")
            lines.append("|---|---:|---:|---:|")
            for wk in ["W256", "W1024"]:
                lines.append(f"| `{wk}` | {fcell(t_dec.get(wk, {}).get('exact_argmax_ns'))} | {fcell(f_cpu.get(wk))} | {fcell(f_gpu.get(wk))} |")
        lines.append("")

    if ctm or ctf:
        lines.append("## 3. Zero-Replay Continual Learning (Domain A Everyday Chat → Domain B Factual Q&A)\n")
        lines.append("| Model | Dom A Before | Dom A After B | **Dom A Forgetting** | Dom B (Plasticity) | **2-Dom Avg BPB** | Train Time |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for label, d in [("**1M Tsetlin (0-FP, `cons=1`)**", ctm), ("1M Transformer (AdamW)", ctf)]:
            if not d or "continual" not in d:
                continue
            mat = d["continual"]
            a0 = mat[0][0]["bpb_x10000"] / 10000.0
            a1 = mat[1][0]["bpb_x10000"] / 10000.0
            b1 = mat[1][1]["bpb_x10000"] / 10000.0
            avg = 0.5 * (a1 + b1)
            tms = d.get("train_ms", 0) / 1000.0
            lines.append(f"| {label} | {a0:.4f} | {a1:.4f} | **{a1 - a0:+.4f}** | {b1:.4f} | **{avg:.4f}** | {tms:.1f}s |")
        lines.append("")

    if samples:
        lines.append("## 4. Side-by-Side Sample Chat Transcripts (`temp=0.70, topk=32`)\n")
        for s in samples:
            lines.append(f"### Prompt: `{s['prompt']}`")
            lines.append(f"- **1M Tsetlin (0-FP CPU, {s['tm_ms']:.1f} ms / {s['tm_tps']:,.0f} tok/s):** {s['tm']}")
            lines.append(f"- **1M Transformer ({s['tf_dev'].upper()}, {s['tf_ms']:.1f} ms / {s['tf_tps']:,.0f} tok/s):** {s['tf']}\n")

    txt = "\n".join(lines) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(txt, encoding="utf-8")
    return txt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spm", default="data/spm_chat2048.model")
    ap.add_argument("--tm-bin", default="./comp_tm_chat")
    ap.add_argument("--tm-ckpt", default="checkpoints/tm_1m.ctm")
    ap.add_argument("--tf-ckpt", default="checkpoints/tf_1m.pt")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--report", default=None)
    ap.add_argument("--batch", action="store_true", help="Run default prompt battery & exit")
    ap.add_argument("--temp", type=float, default=0.70)
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--max-tok", type=int, default=96)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    sp = spm.SentencePieceProcessor()
    sp.load(args.spm)

    tm = TsetlinClient(args.tm_bin, args.tm_ckpt)
    tf = TransformerClient(args.tf_ckpt, args.device)

    try:
        if args.batch:
            samples = []
            for idx, prompt in enumerate(DEFAULT_PROMPTS):
                ctx = encode_turn(sp, [], prompt)
                tm_ids, tm_ms = tm.generate(ctx, args.max_tok, args.temp, args.topk, args.seed + idx)
                tf_ids, tf_ms = tf.generate(ctx, args.max_tok, args.temp, args.topk, args.seed + idx)
                tm_txt = decode_clean(sp, tm_ids)
                tf_txt = decode_clean(sp, tf_ids)
                print_side_by_side(prompt, tm_txt, tm_ms, len(tm_ids), tf_txt, tf_ms, len(tf_ids), tf.device.type)
                samples.append({
                    "prompt": prompt,
                    "tm": tm_txt,
                    "tm_ms": tm_ms,
                    "tm_tps": (len(tm_ids) / max(1e-6, tm_ms / 1000.0)) if tm_ids else 0.0,
                    "tf": tf_txt,
                    "tf_ms": tf_ms,
                    "tf_tps": (len(tf_ids) / max(1e-6, tf_ms / 1000.0)) if tf_ids else 0.0,
                    "tf_dev": tf.device.type,
                })
            if args.report:
                rep = build_report(Path(args.results_dir), samples, Path(args.report))
                print("\n" + rep)
                print(f"Saved report -> {args.report}")
            return

        print("=" * 78)
        print(f"  1M-PARAMETER CHAT ARENA  |  0-FP Tsetlin ({tm.params:,} params) vs. Transformer ({tf.params:,} params, {tf.device})")
        print("  Commands: /teach <Q => A>  /temp <0..1.2>  /topk <N>  /max <N>  /bench  /reset  /quit")
        print("=" * 78)

        tm_hist: list[tuple[str, str]] = []
        tf_hist: list[tuple[str, str]] = []
        turn = 0
        temp, topk, max_tok = args.temp, args.topk, args.max_tok

        while True:
            try:
                user_in = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_in:
                continue
            if user_in in ("/quit", "/exit"):
                break
            if user_in == "/reset":
                tm_hist.clear()
                tf_hist.clear()
                print("  [reset] Cleared conversation history for both models.")
                continue
            if user_in.startswith("/temp "):
                temp = max(0.0, min(1.5, float(user_in.split()[1])))
                print(f"  [cfg] temperature = {temp:.2f}")
                continue
            if user_in.startswith("/topk "):
                topk = max(1, min(64, int(user_in.split()[1])))
                print(f"  [cfg] topk = {topk}")
                continue
            if user_in.startswith("/max "):
                max_tok = max(8, min(256, int(user_in.split()[1])))
                print(f"  [cfg] max_tok = {max_tok}")
                continue
            if user_in == "/bench":
                for idx, prompt in enumerate(DEFAULT_PROMPTS):
                    ctx = encode_turn(sp, [], prompt)
                    tm_ids, tm_ms = tm.generate(ctx, max_tok, temp, topk, args.seed + 100 + idx)
                    tf_ids, tf_ms = tf.generate(ctx, max_tok, temp, topk, args.seed + 100 + idx)
                    print_side_by_side(prompt, decode_clean(sp, tm_ids), tm_ms, len(tm_ids), decode_clean(sp, tf_ids), tf_ms, len(tf_ids), tf.device.type)
                continue
            if user_in.startswith("/teach "):
                body = user_in[7:].strip()
                if "=>" in body:
                    q, a = [x.strip() for x in body.split("=>", 1)]
                else:
                    q, a = body, body
                seq = [ID_END, ID_USER] + sp.encode(q, out_type=int) + [ID_ASST] + sp.encode(a, out_type=int) + [ID_END]
                tm_ms = tm.teach(seq, reps=16)
                tf_ms = tf.teach(seq, reps=16)
                tm_str = f"{tm_ms * 1000.0:.1f} µs" if tm_ms < 1.0 else f"{tm_ms:.1f} ms"
                print(f"  [taught live] Tsetlin (0-FP surgical): {tm_str} | Transformer (AdamW 16 steps): {tf_ms:.1f} ms")
                print("  Now ask the taught question AND an unrelated chat prompt to compare retention vs. forgetting!")
                continue

            turn += 1
            tm_ctx = encode_turn(sp, tm_hist, user_in)
            tf_ctx = encode_turn(sp, tf_hist, user_in)
            tm_ids, tm_ms = tm.generate(tm_ctx, max_tok, temp, topk, args.seed + turn)
            tf_ids, tf_ms = tf.generate(tf_ctx, max_tok, temp, topk, args.seed + turn)
            tm_txt = decode_clean(sp, tm_ids)
            tf_txt = decode_clean(sp, tf_ids)
            print_side_by_side(user_in, tm_txt, tm_ms, len(tm_ids), tf_txt, tf_ms, len(tf_ids), tf.device.type)
            tm_hist.append((user_in, tm_txt))
            tf_hist.append((user_in, tf_txt))
    finally:
        tm.close()


if __name__ == "__main__":
    main()
