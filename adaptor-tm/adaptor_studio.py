#!/usr/bin/env python3
"""
adaptor_studio.py — Adaptor-TM v5.3 Glass-Box Web Workbench Server (Zero Extra Web Dependencies)

Serves the local Glass-Box Workbench UI (`studio_ui/`) backed by a 100%-frozen HuggingFace
`-Instruct` Transformer (`Qwen/Qwen2.5-7B-Instruct`, `1.5B-Instruct`, `0.5B-Instruct`),
strictly 0-FP C99 Tsetlin control plane (`adaptor_core.c`), and portable SQLite `.adlib` library.

Features:
  - Drag-and-drop PDF, Markdown, text, and code ingestion with per-document Tenant & Role ACLs.
  - Live Mode-C ChatML VPrefix-Replay chat with clickable verified citations, 1024-bit GateTM
    POPCNT/peak/margin oscilloscope, Top-6 C99 candidate shortlist, HOT_KV/LAZY_KV cache state,
    and optional Frozen-Base A/B comparison.
  - Live `/remember` & `/update` neural `VetoTM` contradiction retraction with visual state diff.
  - Live Role-ACL caller switcher (`PUBLIC`, `ENG`, `OPS`, `FINANCE`, `HR`, `LEGAL`, `EXEC`, `ADMIN`)
    enforced inside the 0-FP C99 inner loop before candidate scoring.

Usage:
  python3 adaptor_studio.py --model Qwen/Qwen2.5-7B-Instruct --dtype bfloat16 --db studio.adlib --sample
  python3 adaptor_studio.py --model Qwen/Qwen2.5-0.5B-Instruct --db studio_demo.adlib --sample --port 8765
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import threading
import time
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from backbone_hooks import HFAdaptorSession, weight_checksum
from bench_rag_showdown import _resolve_device_dtype
from chat_adlib import DEFAULT_SYSTEM_PROMPT, load_sample_workspace
from doc_library import (
    ROLE_NAME_MAP,
    ROLE_PUBLIC,
    AdaptorDocLibrary,
    format_role_mask,
    parse_role_mask,
)


STUDIO_UI_DIR = Path(__file__).resolve().parent / "studio_ui"


class StudioEngine:
    """Thread-safe controller wrapping a frozen HF backbone + AdaptorDocLibrary."""

    def __init__(
        self,
        model_id: str,
        db_path: str,
        device: str = "auto",
        dtype: str = "auto",
        max_kv_mib: float = 256.0,
        threads: int = 4,
        load_sample_if_empty: bool = False,
    ):
        self.lock = threading.Lock()
        self.db_path = db_path
        torch.set_num_threads(threads)
        dev, dt = _resolve_device_dtype(device, dtype)

        print(f"[Adaptor Studio] Loading 100% frozen {model_id} (device={dev}, dtype={dt}) ...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dt).to(dev)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dt).to(dev)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.sha256 = weight_checksum(self.model)
        setattr(self.model, "_adaptor_v5_sha256", self.sha256)
        print(f"  Loaded {model_id} | sha256={self.sha256[:16]} (100% FROZEN)", flush=True)

        self.session = HFAdaptorSession(
            model_id, w_stm=256, top_k=12, vprefix_mode=True, quant_int8=True,
            pretrained_model=self.model, pretrained_tokenizer=self.tokenizer,
        )
        if db_path == ":memory:":
            self.lib = AdaptorDocLibrary(self.session, db_path=":memory:", max_kv_mib=max_kv_mib, model_sha256=self.sha256)
            self.open_info: dict[str, Any] = {"mode": "IN_MEMORY"}
        else:
            self.lib, self.open_info = AdaptorDocLibrary.open_portable(
                self.session, db_path=db_path, max_kv_mib=max_kv_mib, eager_kv_on_migrate=False,
            )

        self.veto_log: list[dict[str, Any]] = []
        self._mem_doc_ids: dict[tuple[int, int], int] = {}

        if load_sample_if_empty and self.lib.library_stats()["chunks_active"] == 0:
            res = load_sample_workspace(self.lib, eager_kv=False)
            print(f"  [sample] Loaded {len(res)} sample docs into {db_path}.", flush=True)

    def _get_state_unlocked(self) -> dict[str, Any]:
        return {
            "stats": self.lib.library_stats(),
            "open_info": self.open_info,
            "documents": self.lib.list_documents_with_chunks(),
            "veto_log": self.veto_log[-25:],
            "roles": list(ROLE_NAME_MAP.keys()),
        }

    def get_state(self) -> dict[str, Any]:
        with self.lock:
            return self._get_state_unlocked()

    def load_sample(self) -> dict[str, Any]:
        with self.lock:
            res = load_sample_workspace(self.lib, eager_kv=False)
            return {"ok": True, "ingested": res, "state": self._get_state_unlocked()}

    def upload_file(
        self,
        filename: str,
        raw_bytes: bytes,
        tenant_id: int = 1,
        acl_mask: int = ROLE_PUBLIC,
        replace_existing: bool = True,
        auto_retract: bool = False,
    ) -> dict[str, Any]:
        with self.lock:
            if auto_retract:
                self.lib.set_session(self.lib._cur_session_id + 1)
            res = self.lib.ingest_file(
                filename=filename,
                raw_bytes=raw_bytes,
                tenant_id=tenant_id,
                acl_mask=acl_mask,
                replace_existing=replace_existing,
                eager_kv=False,
                auto_retract=auto_retract,
            )
            if res.get("ok") and res.get("retracted_episodes"):
                self._record_veto_events(res["retracted_episodes"], source_label=filename, new_ep=res["episode_ids"][0])
            return {"result": res, "state": self._get_state_unlocked()}

    def _record_veto_events(self, retracted_eps: list[int], source_label: str, new_ep: int) -> None:
        ts = time.strftime("%H:%M:%S")
        for old_ep in retracted_eps:
            row = self.lib.conn.execute(
                """
                SELECT c.page_num, c.section, c.text, d.title
                FROM chunks c JOIN docs d ON c.doc_id = d.doc_id
                WHERE c.episode_id = ?
                """,
                (int(old_ep),),
            ).fetchone()
            self.veto_log.append(
                {
                    "time": ts,
                    "old_episode_id": int(old_ep),
                    "new_episode_id": int(new_ep),
                    "old_title": str(row["title"]) if row else f"ep#{old_ep}",
                    "old_section": str(row["section"]) if row else "",
                    "old_preview": (str(row["text"])[:140] + "...") if (row and len(str(row["text"])) > 140) else (str(row["text"]) if row else ""),
                    "trigger": source_label,
                    "session_id": self.lib._cur_session_id,
                }
            )

    def add_memory(
        self,
        text: str,
        mode: str = "remember",
        tenant_id: int = 1,
        acl_mask: int = ROLE_PUBLIC,
    ) -> dict[str, Any]:
        with self.lock:
            is_upd = str(mode).lower() == "update"
            if is_upd:
                self.lib.set_session(self.lib._cur_session_id + 1)
            key = (int(tenant_id), int(acl_mask))
            did = self._mem_doc_ids.get(key)
            uri = f"memory/live_notes_t{tenant_id}_r{acl_mask}.md"
            if did is None:
                row = self.lib.conn.execute(
                    "SELECT doc_id FROM docs WHERE source_uri = ? AND tenant_id = ? AND status = 'ACTIVE'",
                    (uri, int(tenant_id)),
                ).fetchone()
                if row is not None:
                    did = int(row["doc_id"])
                else:
                    lbl = format_role_mask(int(acl_mask))
                    title = "live_notes.md" if acl_mask == ROLE_PUBLIC else f"live_notes_{lbl.lower()}.md"
                    did = self.lib.register_document(uri, title, tenant_id=int(tenant_id), acl_mask=int(acl_mask))
                self._mem_doc_ids[key] = did

            pg = self.lib._query_max_id("chunks", "page_num") + 1
            info = self.lib.ingest_chunk(
                text.strip(),
                doc_id=did,
                page_num=pg,
                section=("update" if is_upd else "note"),
                tenant_id=int(tenant_id),
                acl_mask=int(acl_mask),
                eager_kv=False,
                auto_retract=is_upd,
                index_sentences=True,
            )
            retracted = [int(e) for e in info["retracted_episodes"]]
            if retracted:
                self._record_veto_events(retracted, source_label=text.strip()[:90], new_ep=int(info["episode_id"]))
            return {
                "ok": True,
                "episode_id": int(info["episode_id"]),
                "doc_id": did,
                "session_id": self.lib._cur_session_id,
                "slots_written": int(info["slots_written"]),
                "retracted_episodes": retracted,
                "state": self._get_state_unlocked(),
            }

    def retract(self, doc_id: int | None = None, episode_id: int | None = None) -> dict[str, Any]:
        with self.lock:
            if episode_id is not None:
                n_s = self.lib.retract_episode(int(episode_id))
                self._record_veto_events([int(episode_id)], source_label="Manual Retraction", new_ep=0)
                return {"ok": True, "retracted_slots": n_s, "state": self._get_state_unlocked()}
            if doc_id is not None:
                n_s = self.lib.retract_document(int(doc_id))
                return {"ok": True, "retracted_slots": n_s, "state": self._get_state_unlocked()}
            return {"ok": False, "error": "Provide doc_id or episode_id"}

    def chat(
        self,
        question: str,
        tenant_id: int = 1,
        role_mask: int = ROLE_PUBLIC,
        respect_gate: bool = True,
        max_episodes: int = 2,
        max_new_tokens: int = 112,
        compare_base: bool = False,
        history: list[tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        with self.lock:
            la = self.lib.query_chat_instruct(
                question,
                system_prompt=DEFAULT_SYSTEM_PROMPT,
                tenant_id=int(tenant_id),
                user_role_mask=int(role_mask),
                enforce_acl=True,
                max_episodes=int(max_episodes),
                max_new_tokens=int(max_new_tokens),
                stop_strings=(),
                respect_gate=bool(respect_gate),
                history_turns=history[-3:] if history else None,
            )
            base_answer = None
            base_ttft_ms = None
            if compare_base:
                clean_p = (
                    f"<|im_start|>system\n{DEFAULT_SYSTEM_PROMPT}<|im_end|>\n"
                    f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
                )
                b_txt, b_ms = self.session.generate_over_episodes(
                    clean_p, ep_kvs_list=None, max_new_tokens=int(max_new_tokens), stop_strings=(),
                )
                base_answer = b_txt.strip()
                base_ttft_ms = round(float(b_ms), 1)

            return {
                "ok": True,
                "question": la.question,
                "answer": la.answer,
                "base_answer": base_answer,
                "base_ttft_ms": base_ttft_ms,
                "gate_open": la.gate_open,
                "top1_pop": la.top1_pop,
                "peak": la.peak,
                "margin": la.margin,
                "open_pop": self.lib.open_pop,
                "peak_floor": self.lib.peak_floor,
                "c99_query_us": round(la.c99_query_us, 1),
                "ttft_ms": round(la.ttft_ms, 1),
                "mounted_kv_toks": la.mounted_kv_toks,
                "cache_hits": la.cache_hits,
                "cache_misses": la.cache_misses,
                "citations": [asdict(c) for c in la.citations],
                "candidates": la.candidates or [],
                "query_stems": la.query_stems or [],
                "caller": {"tenant_id": int(tenant_id), "role_label": format_role_mask(int(role_mask))},
                "state": self._get_state_unlocked(),
            }

    def save_snapshot(self) -> dict[str, Any]:
        with self.lock:
            if self.db_path == ":memory:":
                return {"ok": False, "error": "Running with :memory: DB; start with --db file.adlib to persist."}
            sv = self.lib.save_index_and_cache(self.db_path)
            return {"ok": True, "saved": sv, "state": self._get_state_unlocked()}

    def set_session(self, session_id: int | None = None) -> dict[str, Any]:
        with self.lock:
            nxt = int(session_id) if session_id is not None else (self.lib._cur_session_id + 1)
            self.lib.set_session(max(1, nxt))
            return {"ok": True, "session_id": self.lib._cur_session_id, "state": self._get_state_unlocked()}

    def close(self) -> None:
        with self.lock:
            if self.db_path != ":memory:":
                try:
                    self.lib.save_index_and_cache(self.db_path)
                except Exception:
                    pass
            self.lib.close()
            self.session.core.close()


def make_handler(engine: StudioEngine):
    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            # Quiet standard access logs except errors
            pass

        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0:
                return {}
            if n > 32 * 1024 * 1024:
                raise ValueError("Payload exceeds 32 MiB limit.")
            body = self.rfile.read(n)
            return json.loads(body.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/favicon.ico":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()
                return

            if path == "/api/state":
                try:
                    self._send_json(engine.get_state())
                except Exception as e:
                    self._send_json({"ok": False, "error": str(e)}, status=500)
                return

            if path in ("/", "/index.html"):
                file_path = STUDIO_UI_DIR / "index.html"
            else:
                rel = path.lstrip("/")
                file_path = (STUDIO_UI_DIR / rel).resolve()
                if not str(file_path).startswith(str(STUDIO_UI_DIR.resolve())):
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return

            if not file_path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            ctype, _ = mimetypes.guess_type(str(file_path))
            data = file_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", (ctype or "application/octet-stream") + ("; charset=utf-8" if (ctype or "").startswith("text/") or ctype == "application/javascript" else ""))
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                body = self._read_json()
                if path == "/api/chat":
                    q = str(body.get("question", "")).strip()
                    if not q:
                        self._send_json({"ok": False, "error": "Empty question"}, status=400)
                        return
                    tid = int(body.get("tenant_id", 1))
                    rmask = parse_role_mask(body.get("role_mask", "public"))
                    hist_raw = body.get("history") or []
                    hist = [(str(u), str(a)) for u, a in hist_raw if u and a]
                    res = engine.chat(
                        q,
                        tenant_id=tid,
                        role_mask=rmask,
                        respect_gate=bool(body.get("respect_gate", True)),
                        max_episodes=int(body.get("max_episodes", 2)),
                        max_new_tokens=int(body.get("max_new_tokens", 112)),
                        compare_base=bool(body.get("compare_base", False)),
                        history=hist,
                    )
                    self._send_json(res)
                    return

                if path == "/api/upload":
                    fname = str(body.get("filename", "upload.txt")).strip() or "upload.txt"
                    b64 = str(body.get("content_b64", ""))
                    raw = base64.b64decode(b64) if b64 else str(body.get("text", "")).encode("utf-8")
                    tid = int(body.get("tenant_id", 1))
                    acl = parse_role_mask(body.get("acl_mask", "public"))
                    res = engine.upload_file(
                        filename=fname,
                        raw_bytes=raw,
                        tenant_id=tid,
                        acl_mask=acl,
                        replace_existing=bool(body.get("replace_existing", True)),
                        auto_retract=bool(body.get("auto_retract", False)),
                    )
                    self._send_json(res)
                    return

                if path == "/api/memory":
                    txt = str(body.get("text", "")).strip()
                    if not txt:
                        self._send_json({"ok": False, "error": "Empty memory text"}, status=400)
                        return
                    res = engine.add_memory(
                        text=txt,
                        mode=str(body.get("mode", "remember")),
                        tenant_id=int(body.get("tenant_id", 1)),
                        acl_mask=parse_role_mask(body.get("acl_mask", "public")),
                    )
                    self._send_json(res)
                    return

                if path == "/api/retract":
                    did = body.get("doc_id")
                    eid = body.get("episode_id")
                    res = engine.retract(
                        doc_id=(int(did) if did is not None else None),
                        episode_id=(int(eid) if eid is not None else None),
                    )
                    self._send_json(res)
                    return

                if path == "/api/load-sample":
                    self._send_json(engine.load_sample())
                    return

                if path == "/api/save":
                    self._send_json(engine.save_snapshot())
                    return

                if path == "/api/session":
                    sid = body.get("session_id")
                    self._send_json(engine.set_session(int(sid) if sid is not None else None))
                    return

                self._send_json({"ok": False, "error": f"Unknown endpoint {path}"}, status=404)
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, status=500)

    return StudioHandler


def main() -> None:
    ap = argparse.ArgumentParser(description="Adaptor Studio — Adaptor-TM v5.3 Glass-Box Web Workbench")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct", help="Frozen HF Instruct model ID")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--db", default="studio_workspace.adlib", help="Portable SQLite .adlib path (or :memory:)")
    ap.add_argument("--max-kv-mib", type=float, default=256.0, help="Bounded LRU hot INT8 KV slab cap (MiB)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--sample", action="store_true", help="Preload 4-doc sample workspace if library is empty")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    engine = StudioEngine(
        model_id=args.model,
        db_path=args.db,
        device=args.device,
        dtype=args.dtype,
        max_kv_mib=args.max_kv_mib,
        threads=args.threads,
        load_sample_if_empty=args.sample,
    )
    class _StudioHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    server = _StudioHTTPServer((args.host, args.port), make_handler(engine))
    print(f"\n======================================================================", flush=True)
    print(f"  Adaptor Studio v5.3 Ready -> http://{args.host}:{args.port}", flush=True)
    print(f"  Model: {args.model} (100% Frozen SHA-256={engine.sha256[:16]})", flush=True)
    print(f"  Library: {args.db} ({engine.open_info.get('mode', 'OPEN')})", flush=True)
    print(f"======================================================================\n", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Adaptor Studio] Shutting down and saving snapshot ...", flush=True)
    finally:
        server.server_close()
        engine.close()


if __name__ == "__main__":
    main()
