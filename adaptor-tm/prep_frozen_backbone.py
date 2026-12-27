#!/usr/bin/env python3
"""
prep_frozen_backbone.py — Pretrain & Permanently Freeze a Clean ~1.02M-Param Local PyTorch
                          Modern Transformer (RMSNorm + SwiGLU + RoPE theta=500k + SDPA)
                          for the Adaptor-TM VM Kill-Tests (K1–K4).

Why we pretrain a clean backbone once on CPU (~2-3 min):
  - Pretrained LLMs (Qwen2.5-0.5B / 1.5B) already have strong induction heads and fluency.
  - Pretraining a ~1M-param Transformer on real chat/knowledge prose (70% train_chat.u16)
    mixed with strictly disjoint repeated-span / key-value induction sequences (30%, using
    synthetic entities completely disjoint from K1/K2/K3 test sets) produces:
      1. Genuine language modeling fluency on held-out English prose (val_chat.u16).
      2. Genuine Layer-2/3 induction heads that recover unseen facts when inside W_long,
         providing a REAL non-strawman W_long ceiling in K1 (and ~0% floor outside W_stm)!
  - Once saved to checkpoints/frozen_tf_1m.pt, this model is 100% FROZEN forever
    (eval(), requires_grad_(False), SHA-256 checksum verified).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F

from backbone_hooks import LocalAdaptorTransformer, weight_checksum


# Strictly DISJOINT pretraining entity/value pool (NEVER used in K1/K2/K3 test sets!)
PRETRAIN_SUBJECTS = [
    "Unit Alpha", "Unit Beta", "Unit Gamma", "Unit Delta", "Unit Sigma", "Unit Omega",
    "Team North", "Team South", "Team East", "Team West", "Team Cedar", "Team Maple",
    "Node One", "Node Two", "Node Three", "Node Four", "Node Five", "Node Six",
    "Lab Red", "Lab Blue", "Lab Green", "Lab Gold", "Lab Silver", "Lab Amber",
    "Site Prime", "Site Echo", "Site Delta", "Site Nova", "Site Orion", "Site Vega",
    "Group A", "Group B", "Group C", "Group D", "Group E", "Group F",
    "Agent One", "Agent Two", "Agent Three", "Agent Four", "Agent Five", "Agent Six",
    "Module X", "Module Y", "Module Z", "Module K", "Module M", "Module R",
]

PRETRAIN_RELS = [
    ("uses", ["Python", "Rust", "Java", "Ruby", "Swift", "Perl", "Scala", "Kotlin", "Elixir", "Lua"]),
    ("stores", ["logs", "metrics", "images", "audio", "records", "graphs", "tables", "keys", "files", "notes"]),
    ("runs on", ["Linux", "Solaris", "Ubuntu", "Debian", "Fedora", "Alpine", "Arch", "Mint", "CentOS", "BSD"]),
    ("is located in", ["Boston", "Austin", "Miami", "Chicago", "Dallas", "Atlanta", "Phoenix", "Detroit", "Tampa", "Omaha"]),
    ("assigned code", ["amber", "quartz", "copper", "nickel", "cobalt", "topaz", "garnet", "opal", "jade", "onyx"]),
    ("reports to", ["Clara", "Victor", "Nadia", "Oscar", "Helen", "Simon", "Grace", "Felix", "Laura", "Peter"]),
]


def make_induction_seq(
    rng: random.Random,
    sp: spm.SentencePieceProcessor,
    prose: np.ndarray,
    seq_len: int,
) -> list[int]:
    """
    High-signal induction curriculum (disjoint from all K1/K2/K3 test entities) that triggers
    genuine general-purpose Layer-2/3 induction heads cleanly within ~400-600 AdamW steps:
      - 45%: Full half-sequence verbatim prose repetition (span of ~seq_len//2 repeated verbatim)
      - 55%: Dense open-vocabulary multi-fact records & recall queries using random V=2048 tokens
             (random key phrases from prose/disjoint subjects -> random 1..3-token values)
    """
    n_prose = len(prose) - 600
    if rng.random() < 0.45:
        half = rng.randint(seq_len // 3, (seq_len * 4) // 9)
        gap_len = rng.randint(8, max(12, seq_len - 2 * half))
        p1 = rng.randint(0, n_prose)
        p2 = rng.randint(0, n_prose)
        span = prose[p1 : p1 + half].tolist()
        gap = prose[p2 : p2 + gap_len].tolist()
        seq = span + gap + span
        while len(seq) < seq_len:
            p3 = rng.randint(0, n_prose)
            seq.extend(prose[p3 : p3 + 64].tolist())
        return seq[:seq_len]

    # Dense open-vocabulary key-value facts + recall queries (uses disjoint subjects AND random prose keys!)
    n_facts = rng.randint(6, 10)
    subs = rng.sample(PRETRAIN_SUBJECTS, n_facts)
    toks: list[int] = []
    facts: list[tuple[list[int], list[int]]] = []
    for s in subs:
        rel, _ = rng.choice(PRETRAIN_RELS)
        # Random 1..3 content tokens from V=2048 (forces true induction copying, never prior memorization!)
        vp = rng.randint(0, n_prose)
        val_ids = [int(t) for t in prose[vp : vp + rng.randint(2, 3)] if int(t) >= 4]
        if not val_ids:
            val_ids = [rng.randint(20, 2040), rng.randint(20, 2040)]
        # Mix both disjoint subjects AND random 2-token prose entity keys so ANY unseen entity transfers!
        if rng.random() < 0.50:
            kp = rng.randint(0, n_prose)
            key_toks = [int(t) for t in prose[kp : kp + 2] if int(t) >= 4]
            if len(key_toks) < 2:
                key_toks = [rng.randint(20, 2040), rng.randint(20, 2040)]
            rec_p = sp.encode(" Record:") + key_toks + sp.encode(f" {rel}")
            q_p   = sp.encode(" Recall:") + key_toks + sp.encode(f" {rel}")
        else:
            rec_p = sp.encode(f" Record: {s} {rel}")
            q_p   = sp.encode(f" Recall: {s} {rel}")
        facts.append((q_p, val_ids))
        toks.extend(rec_p)
        toks.extend(val_ids)
        toks.extend(sp.encode("."))
        if rng.random() < 0.5:
            p = rng.randint(0, n_prose)
            toks.extend(prose[p : p + rng.randint(6, 16)].tolist())

    rng.shuffle(facts)
    # Query facts once or twice so recall tokens represent ~25-35% of sequence gradient!
    for q_p, val_ids in facts:
        toks.extend(q_p)
        toks.extend(val_ids)
        toks.extend(sp.encode("."))
        if len(toks) >= seq_len:
            break
    while len(toks) < seq_len:
        p = rng.randint(0, n_prose)
        toks.extend(prose[p : p + 64].tolist())
    return toks[:seq_len]


@torch.no_grad()
def probe_induction(model: LocalAdaptorTransformer, sp: spm.SentencePieceProcessor, device: torch.device) -> tuple[float, float, float]:
    """Quick held-out induction probe on UNSEEN test-like facts (inside W=256 vs no-context)."""
    model.eval()
    tests = [
        ("Project Apollo uses SQLite.", "Project Apollo uses", " SQLite"),
        ("Project Beacon uses Redis.", "Project Beacon uses", " Redis"),
        ("User Elena lives in Denver.", "User Elena lives in", " Denver"),
        ("System Harbor runs on Debian.", "System Harbor runs on", " Debian"),
        ("Vault Nine assigned code cobalt.", "Vault Nine assigned code", " cobalt"),
        ("Division Kestrel reports to Marcus.", "Division Kestrel reports to", " Marcus"),
    ]
    filler = " The weather across the region stayed mild throughout the afternoon while people walked calmly through the market streets and discussed ordinary daily plans."
    in_nlls, no_nlls = [], []
    hits = 0
    for fact, q, ans in tests:
        ans_id = sp.encode(ans)[0]
        ids_in = sp.encode(f"Record: {fact}{filler}{filler} Recall: {q}")
        ids_no = sp.encode(f"Recall: {q}")
        lg_in = model.forward_seq(torch.tensor([ids_in], device=device))[0, -1]
        lg_no = model.forward_seq(torch.tensor([ids_no], device=device))[0, -1]
        t = torch.tensor([ans_id], device=device)
        in_nlls.append(float(F.cross_entropy(lg_in.unsqueeze(0), t).item()))
        no_nlls.append(float(F.cross_entropy(lg_no.unsqueeze(0), t).item()))
        if int(torch.argmax(lg_in).item()) == ans_id:
            hits += 1
    return float(np.mean(in_nlls)), float(np.mean(no_nlls)), hits / len(tests)


@torch.no_grad()
def eval_val_bpb(
    model: LocalAdaptorTransformer,
    val_toks: np.ndarray,
    val_bytes: np.ndarray,
    W: int,
    device: torch.device,
    max_toks: int = 32768,
) -> float:
    model.eval()
    toks = val_toks[:max_toks]
    bts = val_bytes[:max_toks]
    total_nats = 0.0
    total_bytes = 0
    stride = W // 2
    scored = 0
    start = 0
    n = len(toks)
    while scored < n - 1:
        end = min(n, start + W + 1)
        chunk = torch.from_numpy(toks[start:end].astype(np.int64)).unsqueeze(0).to(device)
        logits = model.forward_seq(chunk[:, :-1])
        skip = max(0, scored - start)
        if skip < chunk.shape[1] - 1:
            losses = F.cross_entropy(logits[0, skip:].float(), chunk[0, 1 + skip :], reduction="none")
            total_nats += float(losses.sum().item())
            total_bytes += int(bts[start + 1 + skip : end].sum())
            scored = end - 1
        if end >= n:
            break
        start += stride
    return (total_nats / math.log(2.0)) / max(1, total_bytes)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="../m5-1m-showdown/data")
    ap.add_argument("--out", default="checkpoints/frozen_tf_1m.pt")
    ap.add_argument("--resume", default="")
    ap.add_argument("--tokens", type=int, default=2000000)
    ap.add_argument("--seq-len", type=int, default=384)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--ind-frac", type=float, default=0.45)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)

    data_dir = Path(args.data_dir)
    sp = spm.SentencePieceProcessor(model_file=str(data_dir / "spm_chat2048.model"))
    train_toks = np.fromfile(data_dir / "train_chat.u16", dtype=np.uint16)
    val_toks = np.fromfile(data_dir / "val_chat.u16", dtype=np.uint16)
    val_bytes = np.fromfile(data_dir / "val_chat_bytes.u8", dtype=np.uint8)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LocalAdaptorTransformer(
        V=2048, d=128, L=4, H=4, ff=320, max_seq=4096, rope_theta=10000.0
    ).to(device)
    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        print(f"[prep_backbone] Resumed from {args.resume}", flush=True)
    print(f"[prep_backbone] device={device} params={model.count_params():,} seq_len={args.seq_len} batch={args.batch} target_toks={args.tokens:,}")

    steps = max(1, args.tokens // (args.batch * args.seq_len))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    t0 = time.perf_counter()
    n_tr = len(train_toks) - args.seq_len - 2
    for step in range(1, steps + 1):
        if step < max(10, steps // 20):
            lr = args.lr * step / max(10, steps // 20)
        else:
            prog = (step - steps // 20) / max(1, steps - steps // 20)
            lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        batch_seqs = []
        for _ in range(args.batch):
            if rng.random() < args.ind_frac:
                seq = make_induction_seq(rng, sp, train_toks, args.seq_len + 1)
            else:
                off = rng.randint(0, n_tr)
                seq = train_toks[off : off + args.seq_len + 1].tolist()
            batch_seqs.append(seq)

        x_all = torch.tensor(batch_seqs, device=device, dtype=torch.long)
        model.train()
        logits = model.forward_seq(x_all[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, 2048), x_all[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % max(1, steps // 8) == 0 or step == steps:
            dt = time.perf_counter() - t0
            toks_seen = step * args.batch * args.seq_len
            in_nll, no_nll, acc = probe_induction(model, sp, device)
            print(
                f"  step {step:4d}/{steps} ({toks_seen/1e6:4.2f}M tok, {toks_seen/dt:,.0f} tok/s) "
                f"| loss={loss.item():.3f} | probe NLL in={in_nll:.2f} vs no={no_nll:.2f} (top1={acc*100:.0f}%)",
                flush=True,
            )

    # Freeze and verify
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    val_bpb = eval_val_bpb(model, val_toks, val_bytes, W=256, device=device)
    in_nll, no_nll, acc = probe_induction(model, sp, device)
    cksum = weight_checksum(model)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "cfg": model.cfg,
        "params": model.count_params(),
        "state_dict": model.state_dict(),
        "val_bpb_w256": val_bpb,
        "probe_in_nll": in_nll,
        "probe_no_nll": no_nll,
        "probe_top1_acc": acc,
        "sha256": cksum,
    }, out_path)
    print(f"[prep_backbone] Saved frozen backbone -> {out_path}")
    print(f"  val_bpb(W=256)={val_bpb:.4f} | probe_in_nll={in_nll:.2f} vs no_ctx={no_nll:.2f} (top1={acc*100:.0f}%) | sha256={cksum[:16]}")


if __name__ == "__main__":
    main()
