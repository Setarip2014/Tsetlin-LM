#!/usr/bin/env python3
"""
baseline_causal_transformer.py — size-matched FP32 Causal Transformer opponent for unified-tm.

Same word-8192 vocabulary, same training stream (data/lm_train.u16), same validation stream with
true byte lengths (data/lm_val_bytes.u8) and delayed-recall / content tags (data/lm_val_tag.u8),
same generative episodes (data/gen_test.ugen) with the identical FluencyVeto + BBVeto + M-rollout
majority protocol, and the same continual Domain A -> B -> C protocol (zero replay).

Architecture: pre-LN decoder, ALiBi positional bias (so a T=512-trained model can be evaluated at
W=2048), GELU FFN 4d, tied input/output embeddings.  Default d=192, L=5, H=4  ->  ~3.8M params.

Evaluation of long context uses sliding windows of W tokens with stride S: every scored token sees
between W-S and W tokens of left context (S = W/8 by default).

Usage:
  python3 baseline_causal_transformer.py --mode lm --json results_u_tf_lm.json
  python3 baseline_causal_transformer.py --mode continual --json results_u_tf_continual.json
"""
import argparse, json, math, os, struct, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

V = 8192
CATS = (1327, 1204, 1760)  # animal, person, vehicle (0-indexed vocab.txt)
STOP = 24                  # ids < 24 are function words / specials (same as unified_tm.c U_STOP)
QWIN = 8


def alibi_slopes(h):
    start = 2 ** (-8.0 / h)
    return torch.tensor([start ** (i + 1) for i in range(h)])


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 4 * d)
        self.fc2 = nn.Linear(4 * d, d)

    def forward(self, x, bias):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class CausalTF(nn.Module):
    def __init__(self, d=192, L=5, h=4):
        super().__init__()
        self.h = h
        self.emb = nn.Embedding(V, d)
        self.blocks = nn.ModuleList([Block(d, h) for _ in range(L)])
        self.lnf = nn.LayerNorm(d)
        self.register_buffer("slopes", alibi_slopes(h), persistent=False)
        self._bias_cache = {}
        nn.init.normal_(self.emb.weight, std=0.02)

    def bias(self, T):
        if T not in self._bias_cache:
            pos = torch.arange(T)
            rel = (pos[None, :] - pos[:, None]).float()          # j - i (<= 0 for the past)
            b = self.slopes[:, None, None] * rel[None]
            b = b.masked_fill(rel[None] > 0, float("-inf"))
            self._bias_cache[T] = b[None]                         # [1, H, T, T]
        return self._bias_cache[T]

    def forward(self, idx):
        x = self.emb(idx)
        b = self.bias(idx.shape[1])
        for blk in self.blocks:
            x = blk(x, b)
        return self.lnf(x) @ self.emb.weight.t()


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def load_u16(p, maxn=0):
    a = np.fromfile(p, dtype=np.uint16)
    return a[:maxn] if maxn else a


def vocab_wlen(vocab_path):
    wl = np.ones(V, dtype=np.int64)
    with open(vocab_path) as f:
        for i, line in enumerate(f):
            if i >= V:
                break
            wl[i] = len(line.rstrip("\r\n")) + 1
    wl[0] = 1
    wl[1] = 8
    return wl


def train_stream(model, toks, T, bs, lr, epochs, seed, log_tag, warmup=100, lr_min_frac=0.1):
    g = torch.Generator().manual_seed(seed)
    n_seq = (len(toks) - 1) // T
    data = torch.from_numpy(toks[: n_seq * T + 1].astype(np.int64))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    steps = epochs * math.ceil(n_seq / bs)
    step = 0
    t0 = time.time()
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n_seq, generator=g)
        for i in range(0, n_seq, bs):
            ids = perm[i : i + bs]
            x = torch.stack([data[j * T : j * T + T] for j in ids.tolist()])
            y = torch.stack([data[j * T + 1 : j * T + T + 1] for j in ids.tolist()])
            cur = lr * min(1.0, (step + 1) / warmup)
            if step >= warmup:
                pr = (step - warmup) / max(1, steps - warmup)
                cur = lr * (lr_min_frac + (1 - lr_min_frac) * 0.5 * (1 + math.cos(math.pi * pr)))
            for pg in opt.param_groups:
                pg["lr"] = cur
            loss = F.cross_entropy(model(x).view(-1, V), y.view(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 50 == 0 or step == steps:
                el = time.time() - t0
                print(f"  [{log_tag}] step {step}/{steps} loss {loss.item() / math.log(2):.3f} bits  {el:.0f}s", flush=True)
    model.eval()
    return time.time() - t0


@torch.no_grad()
def eval_bits(model, toks, W, stride):
    """Per-token bits of toks[1:], each scored with W-stride..W tokens of left context (first window: all)."""
    n = len(toks)
    out = np.zeros(n, dtype=np.float64)
    data = torch.from_numpy(toks.astype(np.int64))
    pos = 0  # next target index to score (targets are 1..n-1)
    start = 0
    t0 = time.time()
    while True:
        end = min(start + W, n)
        x = data[start:end][None]
        logp = F.log_softmax(model(x)[0].float(), dim=-1)
        tgt = data[start + 1 : end + 1] if end < n else data[start + 1 : end]
        lp = logp[: len(tgt)].gather(1, tgt[:, None])[:, 0]
        first = max(pos, start + 1)
        for_idx = torch.arange(start + 1, start + 1 + len(tgt))
        sel = for_idx >= first
        out[for_idx[sel].numpy()] = (-lp[sel] / math.log(2)).numpy()
        pos = start + 1 + len(tgt)
        if pos >= n:
            break
        start += stride if start + W < n else W
        if start + 1 > pos:
            start = pos - 1
    return out[1:], time.time() - t0


def summarize(bits, bytes_, tag):
    b = bits.sum()
    r = {"bits": float(b), "bytes": int(bytes_.sum()), "ntok": int(len(bits)),
         "bpb": float(b / bytes_.sum()), "bpt": float(b / len(bits))}
    if tag is not None:
        rec = (tag & 1) > 0
        con = (tag & 2) > 0
        r["rec_bpb"] = float(bits[rec].sum() / bytes_[rec].sum())
        r["rec_ntok"] = int(rec.sum())
        r["content_bpb"] = float(bits[con].sum() / bytes_[con].sum())
    return r


def load_gen(p):
    with open(p, "rb") as f:
        magic, n = struct.unpack("<II", f.read(8))
        assert magic == 0x5547454E
        eps = []
        for _ in range(n):
            plen, ans, ty, inctx = struct.unpack("<4H", f.read(8))
            pr = list(struct.unpack(f"<{plen}H", f.read(2 * plen)))
            eps.append((pr, ans, ty, inctx))
    return eps


@torch.no_grad()
def gen_eval(model, eps, M, rollout_len, seed):
    g = torch.Generator().manual_seed(seed)
    st = {t: dict(n=0, greedy=0, top5=0, m_veto=0, cat3=0, ans_bits=0.0) for t in range(3)}
    t0 = time.time()
    for pr, ans, ty, _ in eps:
        ty = min(ty, 2)
        L = len(pr)
        logp = F.log_softmax(model(torch.tensor(pr)[None])[0, -1], -1)
        lp = logp.clone()
        lp[:2] = -float("inf")
        best = int(lp.argmax())
        rank = int((lp > lp[ans]).sum())
        s = st[ty]
        s["n"] += 1
        s["greedy"] += int(best == ans)
        s["top5"] += int(rank < 5)
        s["ans_bits"] += float(-logp[ans] / math.log(2))
        if ty == 2:
            s["cat3"] += int(CATS[int(torch.stack([logp[c] for c in CATS]).argmax())] == ans)
        qwords = []
        for k in range(L - 3, max(-1, L - 4 - QWIN), -1):
            if pr[k] == 0:
                break
            if pr[k] >= STOP:
                qwords.append(pr[k])
            if len(qwords) >= QWIN:
                break
        probs = logp.exp()
        surv = []
        for _ in range(M):
            tk = int(torch.multinomial(probs, 1, generator=g))
            veto = tk < 2 or tk == pr[-1] or tk in qwords
            if not veto and rollout_len > 1:
                seq = pr + [tk]
                for _s in range(1, rollout_len):
                    p2 = F.softmax(model(torch.tensor(seq[-2048:])[None])[0, -1], -1)
                    nx = int(torch.multinomial(p2, 1, generator=g))
                    if nx == 1 or nx == seq[-1]:
                        veto = True
                        break
                    seq.append(nx)
            if not veto:
                surv.append((tk, float(-logp[tk])))
        if surv:
            cnt = {}
            for tk, _ in surv:
                cnt[tk] = cnt.get(tk, 0) + 1
            pick = min(surv, key=lambda z: (-cnt[z[0]], z[1]))[0]
            s["m_veto"] += int(pick == ans)
    return st, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="lm", choices=["lm", "continual"])
    ap.add_argument("--train", default="data/lm_train.u16")
    ap.add_argument("--val", default="data/lm_val.u16")
    ap.add_argument("--val-bytes", default="data/lm_val_bytes.u8")
    ap.add_argument("--val-tag", default="data/lm_val_tag.u8")
    ap.add_argument("--gen", default="data/gen_test.ugen")
    ap.add_argument("--vocab", default="../concept-tm/data/vocab.txt")
    ap.add_argument("--dom", default="../concept-tm/data/dom_{}_{}.u16")
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--layers", type=int, default=5)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--eval-W", default="512,2048")
    ap.add_argument("--stride-div", type=int, default=8)
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--rollout-len", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-ckpt", default="")
    ap.add_argument("--load-ckpt", default="")
    ap.add_argument("--stage", type=int, default=-1)
    ap.add_argument("--json", default="results_u_tf.json")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    model = CausalTF(a.d, a.layers, a.heads)
    if a.load_ckpt and os.path.exists(a.load_ckpt):
        model.load_state_dict(torch.load(a.load_ckpt, map_location="cpu", weights_only=True))
        print(f"[tf] loaded {a.load_ckpt}", flush=True)
    npar = n_params(model)
    res = {"arm": "causal_transformer", "params": npar, "fp32_bytes": 4 * npar, "d": a.d, "layers": a.layers,
           "heads": a.heads, "T_train": a.T, "bs": a.bs, "lr": a.lr, "epochs": a.epochs, "threads": a.threads}
    print(f"[tf] params={npar} ({4 * npar / 2**20:.2f} MiB fp32)", flush=True)
    wl = vocab_wlen(a.vocab)

    if a.mode == "lm":
        tr = load_u16(a.train, a.max_train)
        res["train_tokens"] = int(len(tr))
        if not a.load_ckpt:
            res["train_s"] = train_stream(model, tr, a.T, a.bs, a.lr, a.epochs, a.seed, "train")
            if a.save_ckpt:
                torch.save(model.state_dict(), a.save_ckpt)
                print(f"[tf] saved {a.save_ckpt}", flush=True)
        else:
            res["train_s"] = 0.0
        va = load_u16(a.val, a.max_val)
        vb = np.fromfile(a.val_bytes, dtype=np.uint8)[: len(va)].astype(np.float64)
        vt = np.fromfile(a.val_tag, dtype=np.uint8)[: len(va)]
        res["val"] = {}
        for W in [int(w) for w in a.eval_W.split(",")]:
            stride = max(1, W // a.stride_div)
            bits, secs = eval_bits(model, va, W, stride)
            r = summarize(bits, vb[1:], vt[1:])
            r["stride"] = stride
            r["eval_s"] = secs
            res["val"][f"W{W}"] = r
            print(f"[tf] val W={W} stride={stride} BPB={r['bpb']:.4f} bits/tok={r['bpt']:.4f} "
                  f"delayed-recall BPB={r['rec_bpb']:.4f} content BPB={r['content_bpb']:.4f} ({secs:.0f}s)", flush=True)
        if a.gen and os.path.exists(a.gen):
            st, secs = gen_eval(model, load_gen(a.gen), a.M, a.rollout_len, a.seed)
            res["gen"] = [dict(type=t, **st[t]) for t in range(3)]
            res["gen_s"] = secs
            for t in range(3):
                s = st[t]
                print(f"[tf] gen type{t} n={s['n']} greedy={s['greedy']} top5={s['top5']} M{a.M}-veto={s['m_veto']} "
                      f"cat3={s['cat3']} ans_bits={s['ans_bits'] / max(1, s['n']):.2f}", flush=True)
    else:
        doms = "ABC"
        tr = [load_u16(a.dom.format(d, "train"), a.max_train) for d in doms]
        va = [load_u16(a.dom.format(d, "val"), a.max_val) for d in doms]
        stages = [a.stage] if 0 <= a.stage < 3 else [0, 1, 2]
        mat = []
        tot = 0.0
        for s in stages:
            tot += train_stream(model, tr[s], a.T, a.bs, a.lr, a.epochs, a.seed + s, f"dom{doms[s]}")
            if a.save_ckpt:
                torch.save(model.state_dict(), a.save_ckpt)
                print(f"[tf] saved {a.save_ckpt}", flush=True)
            row = []
            for d in range(3):
                bits, _ = eval_bits(model, va[d], a.T, a.T // a.stride_div)
                by = wl[va[d][1:]].astype(np.float64)
                r = summarize(bits, by, None)
                row.append(r)
                print(f"[tf] after {doms[s]} -> val {doms[d]} BPB={r['bpb']:.4f} bits/tok={r['bpt']:.4f}", flush=True)
            mat.append(row)
        res["continual"] = mat
        res["stage"] = a.stage
        res["train_s"] = tot
    with open(a.json, "w") as f:
        json.dump(res, f, indent=1)
    print(f"[tf] wrote {a.json}", flush=True)


if __name__ == "__main__":
    main()
