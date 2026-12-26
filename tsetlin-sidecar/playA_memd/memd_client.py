#!/usr/bin/env python3
"""
memd_client.py — Clean Python client & context-formatter for Play A (tm_memd, 0-FP C99 daemon).

Works with ANY LLM (local Qwen/Muse via Ollama/MLX/llama.cpp, or frontier APIs) over a
sub-millisecond stdio bridge with zero GPU/VRAM overhead.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class QueryResult:
    us: int = 0
    bb_facts: list[dict] = field(default_factory=list)
    bb_derived: list[dict] = field(default_factory=list)
    episodes: list[dict] = field(default_factory=list)

    def format_prompt_block(self) -> str:
        lines: list[str] = []
        if self.bb_facts or self.bb_derived:
            lines.append("[ACTIVE VERIFIED STATE — Ground Truth (superseded facts already retracted)]")
            for f in self.bb_facts:
                lines.append(f"- {f['subj']} | {f['rel']} | {f['obj']} (turn {f['turn']})")
            for d in self.bb_derived:
                lines.append(f"- {d['subj']} | {d['rel']} | {d['obj']} (derived {d['hops']}-hop via {d['via']})")
        if self.episodes:
            lines.append("[RELEVANT ACTIVE EPISODES — 1-Hop & 2-Hop vpopcntq Recall]")
            for e in self.episodes:
                lines.append(f"- [hop {e['hop']}, turn {e['turn']}, popcnt={e['score']}] {e['text']}")
        return "\n".join(lines)


@dataclass
class VetoResult:
    vetoed: bool
    reason: str
    vote: int
    us: int
    detail: str = ""
    fix: str = ""


class MemDaemonClient:
    """Persistent subprocess wrapper around the strictly 0-FP C99 tm_memd daemon."""

    def __init__(
        self,
        bin_path: str | Path | None = None,
        codebook: str | Path | None = None,
        vocab: str | Path | None = None,
        snapshot: str | Path | None = None,
    ):
        here = Path(__file__).resolve().parent
        self.bin_path = Path(bin_path) if bin_path else (here / "tm_memd")
        cmd = [str(self.bin_path), "--serve"]
        if codebook and vocab and Path(codebook).exists() and Path(vocab).exists():
            cmd += ["--codebook", str(codebook), "--vocab", str(vocab)]
        if snapshot and Path(snapshot).exists():
            cmd += ["--load", str(snapshot)]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None and self.proc.stdin is not None
        ready = self.proc.stdout.readline().strip()
        if not ready.startswith("READY"):
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"tm_memd failed to start: {ready!r}\n{err}")
        self.ready_info = ready

    def _send(self, line: str) -> str:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        clean = line.replace("\n", " ").replace("\r", " ")
        self.proc.stdin.write(clean + "\n")
        self.proc.stdin.flush()
        return self.proc.stdout.readline().strip()

    def reset(self) -> None:
        self._send("RESET")

    def ingest(self, text: str, turn_id: int = 0, role: str = "user") -> dict:
        resp = self._send(f"INGEST {role} {turn_id} | {text}")
        out = {"raw": resp}
        for part in resp.split()[1:]:
            if "=" in part:
                k, v = part.split("=", 1)
                out[k] = int(v)
        return out

    def assert_fact(self, subj: str, rel: str, obj: str, turn_id: int = 0, functional: bool = True) -> dict:
        resp = self._send(f"ASSERT {turn_id} | {subj} | {rel} | {obj} | {1 if functional else 0}")
        out = {"raw": resp}
        for part in resp.split()[1:]:
            if "=" in part:
                k, v = part.split("=", 1)
                out[k] = int(v)
        return out

    def retract_fact(self, subj: str, rel: str, obj: str = "") -> int:
        resp = self._send(f"RETRACT 0 | {subj} | {rel} | {obj}")
        for part in resp.split()[1:]:
            if part.startswith("count="):
                return int(part.split("=", 1)[1])
        return 0

    def query(self, question: str, topk: int = 4) -> QueryResult:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        clean = question.replace("\n", " ").replace("\r", " ")
        self.proc.stdin.write(f"QUERY {topk} | {clean}\n")
        self.proc.stdin.flush()
        qr = QueryResult()
        head = self.proc.stdout.readline().strip()
        for part in head.split()[1:]:
            if part.startswith("us="):
                qr.us = int(part.split("=", 1)[1])
        while True:
            ln = self.proc.stdout.readline().strip()
            if not ln or ln == "QUERY_END":
                break
            if ln.startswith("BB_FACT "):
                meta, _, rest = ln.partition(" | ")
                parts = [p.strip() for p in rest.split(" | ")]
                kv = dict(x.split("=", 1) for x in meta.split()[1:] if "=" in x)
                if len(parts) >= 3:
                    qr.bb_facts.append({"id": int(kv.get("id", 0)), "turn": int(kv.get("turn", 0)), "subj": parts[0], "rel": parts[1], "obj": parts[2]})
            elif ln.startswith("BB_DERIVED "):
                meta, _, rest = ln.partition(" | ")
                parts = [p.strip() for p in rest.split(" | ")]
                kv = dict(x.split("=", 1) for x in meta.split()[1:] if "=" in x)
                if len(parts) >= 3:
                    qr.bb_derived.append({"hops": int(kv.get("hops", 2)), "via": kv.get("via", ""), "subj": parts[0], "rel": parts[1], "obj": parts[2]})
            elif ln.startswith("EP_HIT "):
                meta, _, txt = ln.partition(" | ")
                kv = dict(x.split("=", 1) for x in meta.split()[1:] if "=" in x)
                qr.episodes.append({
                    "hop": int(kv.get("hop", 1)),
                    "id": int(kv.get("id", 0)),
                    "turn": int(kv.get("turn", 0)),
                    "score": int(kv.get("score", 0)),
                    "text": txt,
                })
        return qr

    def veto_reset(self) -> None:
        self._send("VETO_RESET")

    def veto_check(self, sentence: str) -> VetoResult:
        resp = self._send(f"VETO_CHECK | {sentence}")
        if resp.startswith("VETO "):
            head, _, tail = resp.partition(" | ")
            hp = head.split()
            reason = hp[1] if len(hp) > 1 else "VETO"
            vote = int(hp[2]) if len(hp) > 2 else 1
            us = int(hp[3]) if len(hp) > 3 else 0
            detail, _, fix = tail.partition(" | ")
            return VetoResult(True, reason, vote, us, detail.strip(), fix.strip())
        hp = resp.split()
        vote = int(hp[1]) if len(hp) > 1 else 0
        us = int(hp[2]) if len(hp) > 2 else 0
        return VetoResult(False, "OK", vote, us)

    def veto_commit(self, full_response: str) -> None:
        self._send(f"VETO_COMMIT | {full_response}")

    def state(self) -> tuple[list[dict], list[dict]]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write("STATE\n")
        self.proc.stdin.flush()
        self.proc.stdout.readline()
        active, derived = [], []
        while True:
            ln = self.proc.stdout.readline().strip()
            if not ln or ln == "STATE_END":
                break
            meta, _, rest = ln.partition(" | ")
            parts = [p.strip() for p in rest.split(" | ")]
            kv = dict(x.split("=", 1) for x in meta.split()[1:] if "=" in x)
            if ln.startswith("ACTIVE ") and len(parts) >= 3:
                active.append({"id": int(kv.get("id", 0)), "turn": int(kv.get("turn", 0)), "subj": parts[0], "rel": parts[1], "obj": parts[2]})
            elif ln.startswith("DERIVED ") and len(parts) >= 3:
                derived.append({"hops": int(kv.get("hops", 2)), "via": kv.get("via", ""), "subj": parts[0], "rel": parts[1], "obj": parts[2]})
        return active, derived

    def history(self, entity: str = "") -> list[dict]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(f"HISTORY | {entity}\n")
        self.proc.stdin.flush()
        self.proc.stdout.readline()
        rows = []
        while True:
            ln = self.proc.stdout.readline().strip()
            if not ln or ln == "HISTORY_END":
                break
            if ln.startswith("HIST "):
                meta, _, rest = ln.partition(" | ")
                parts = [p.strip() for p in rest.split(" | ")]
                kv = dict(x.split("=", 1) for x in meta.split()[1:] if "=" in x)
                if len(parts) >= 3:
                    rows.append({
                        "id": int(kv.get("id", 0)),
                        "turn": int(kv.get("turn", 0)),
                        "status": kv.get("status", "ACTIVE"),
                        "superseded_by": int(kv.get("sup", -1)),
                        "subj": parts[0],
                        "rel": parts[1],
                        "obj": parts[2],
                    })
        return rows

    def save(self, path: str | Path) -> bool:
        return self._send(f"SAVE {path}") == "SAVED"

    def load(self, path: str | Path) -> bool:
        return self._send(f"LOAD {path}") == "LOADED"

    def stats(self) -> dict:
        resp = self._send("STATS")
        out = {}
        for part in resp.split()[1:]:
            if "=" in part:
                k, v = part.split("=", 1)
                out[k] = int(v)
        return out

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()
