#!/usr/bin/env python3
"""
doc_ingest.py — Zero-Dependency Real-File Loader & Structure-Aware Chunker for Adaptor-TM v5.3

Supports:
  - PDF (`.pdf`): exact per-page extraction via PyMuPDF (`fitz`) -> `pypdf` / `PyPDF2` ->
    `pdftotext` -> built-in pure-Python FlateDecode PDF text-stream fallback.
  - Markdown (`.md`, `.markdown`): heading-aware section tracking (`#`, `##`, `###`) +
    paragraph-aligned chunking with exact `(char_start, char_end)` offsets.
  - Plain text & source code (`.txt`, `.rst`, `.log`, `.py`, `.c`, `.h`, `.js`, `.ts`, etc.):
    clean paragraph/block chunking with exact character offsets and page/line labels.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


SUPPORTED_EXTENSIONS = {
    ".pdf", ".md", ".markdown", ".txt", ".rst", ".log", ".csv", ".json",
    ".py", ".c", ".h", ".cpp", ".hpp", ".js", ".ts", ".rs", ".go", ".sh", ".yaml", ".yml", ".toml",
}


@dataclass
class IngestChunk:
    page_num: int
    section: str
    char_start: int
    char_end: int
    text: str


# ---------- Pure-Python Fallback PDF Text Extractor (Zero External Dependencies) ----------

_PDF_OBJ_RE = re.compile(rb"(\d+)\s+\d+\s+obj\b(.*?)\bendobj", re.S)
_PDF_STREAM_RE = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.S)


def _pdf_unescape_literal(raw: bytes) -> str:
    out = bytearray()
    i = 0
    n = len(raw)
    while i < n:
        b = raw[i]
        if b == 0x5C and i + 1 < n:  # backslash
            nxt = raw[i + 1]
            if nxt in (0x6E, 0x72, 0x74, 0x62, 0x66):  # n r t b f
                esc = {0x6E: 10, 0x72: 13, 0x74: 9, 0x62: 8, 0x66: 12}[nxt]
                out.append(esc)
                i += 2
                continue
            if 0x30 <= nxt <= 0x37:  # octal
                oct_s = raw[i + 1 : i + 4]
                m = re.match(rb"[0-7]{1,3}", oct_s)
                if m:
                    out.append(int(m.group(0), 8) & 0xFF)
                    i += 1 + len(m.group(0))
                    continue
            out.append(nxt)
            i += 2
            continue
        out.append(b)
        i += 1
    try:
        return out.decode("utf-8")
    except UnicodeDecodeError:
        return out.decode("latin-1", errors="replace")


def _extract_pdf_bt_et_text(stream_bytes: bytes) -> str:
    """Parse PDF content-stream `BT ... ET` text operators (`Tj`, `TJ`, `'`, `\"`)."""
    chunks: list[str] = []
    for bt_m in re.finditer(rb"\bBT\b(.*?)\bET\b", stream_bytes, flags=re.S):
        block = bt_m.group(1)
        # Extract literal strings inside (...) before Tj / ' / " or inside [...] TJ
        pos = 0
        nb = len(block)
        cur_line: list[str] = []
        while pos < nb:
            c = block[pos]
            if c == 0x28:  # '(' literal string with balanced parens
                depth = 1
                j = pos + 1
                buf = bytearray()
                while j < nb and depth > 0:
                    ch = block[j]
                    if ch == 0x5C and j + 1 < nb:
                        buf.append(ch)
                        buf.append(block[j + 1])
                        j += 2
                        continue
                    if ch == 0x28:
                        depth += 1
                    elif ch == 0x29:
                        depth -= 1
                        if depth == 0:
                            j += 1
                            break
                    buf.append(ch)
                    j += 1
                txt = _pdf_unescape_literal(bytes(buf))
                if txt:
                    cur_line.append(txt)
                pos = j
                continue
            # Line breaks on Td / TD / T* / '
            if block[pos : pos + 2] in (b"Td", b"TD", b"T*"):
                if cur_line:
                    chunks.append("".join(cur_line))
                    cur_line = []
                pos += 2
                continue
            pos += 1
        if cur_line:
            chunks.append("".join(cur_line))
    text = "\n".join(c.strip() for c in chunks if c.strip())
    return re.sub(r"[ \t]+", " ", text).strip()


def _extract_pdf_pages_pure_python(pdf_bytes: bytes) -> list[str]:
    """Best-effort pure-Python PDF page/stream text extraction when no PDF library is installed."""
    pages: list[str] = []
    for m in _PDF_OBJ_RE.finditer(pdf_bytes):
        body = m.group(2)
        sm = _PDF_STREAM_RE.search(body)
        if not sm:
            continue
        raw_stream = sm.group(1)
        if b"/FlateDecode" in body:
            try:
                raw_stream = zlib.decompress(raw_stream)
            except zlib.error:
                try:
                    raw_stream = zlib.decompress(raw_stream.strip())
                except zlib.error:
                    continue
        if b"BT" in raw_stream and (b"Tj" in raw_stream or b"TJ" in raw_stream):
            txt = _extract_pdf_bt_et_text(raw_stream)
            if txt and len(txt) >= 8:
                pages.append(txt)
    return pages


def extract_pdf_pages(pdf_path: Path | None = None, pdf_bytes: bytes | None = None) -> tuple[list[str], str]:
    """
    Extract exact per-page UTF-8 text from a PDF using the best available backend:
      1. PyMuPDF (`fitz`)
      2. `pypdf` / `PyPDF2`
      3. `pdftotext` CLI (poppler)
      4. Built-in pure-Python FlateDecode `BT/ET` parser (zero dependencies!)
    Returns `(pages_list, backend_name)`.
    """
    raw = pdf_bytes if pdf_bytes is not None else (pdf_path.read_bytes() if pdf_path else b"")
    if not raw:
        return [], "empty"

    # 1. PyMuPDF (fitz)
    try:
        import fitz  # type: ignore

        doc = fitz.open(stream=raw, filetype="pdf")
        pages = [str(p.get_text("text") or "").strip() for p in doc]
        doc.close()
        if any(pages):
            return pages, "pymupdf"
    except Exception:
        pass

    # 2. pypdf / PyPDF2
    for mod_name in ("pypdf", "PyPDF2"):
        try:
            import io

            mod = __import__(mod_name)
            reader = mod.PdfReader(io.BytesIO(raw))
            pages = [str(p.extract_text() or "").strip() for p in reader.pages]
            if any(pages):
                return pages, mod_name
        except Exception:
            pass

    # 3. pdftotext (poppler-utils)
    if shutil.which("pdftotext"):
        tmp_path: str | None = None
        try:
            if pdf_path is not None and pdf_path.exists():
                src = str(pdf_path)
            else:
                fd, tmp_path = tempfile.mkstemp(suffix=".pdf")
                os.close(fd)
                Path(tmp_path).write_bytes(raw)
                src = tmp_path
            proc = subprocess.run(
                ["pdftotext", "-layout", src, "-"],
                capture_output=True,
                check=True,
                timeout=30,
            )
            txt = proc.stdout.decode("utf-8", errors="replace")
            pages = [p.strip() for p in txt.split("\x0c")]
            if pages and not pages[-1]:
                pages.pop()
            if any(pages):
                return pages, "pdftotext"
        except Exception:
            pass
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    # 4. Zero-dependency pure-Python FlateDecode parser
    pages = _extract_pdf_pages_pure_python(raw)
    return pages, "pure_python_pdf"


# ---------- Clean Paragraph & Heading-Aware Chunking ----------

def _pack_paragraphs(
    paragraphs: list[tuple[int, int, str]],
    page_num: int,
    section: str,
    max_words: int = 190,
    min_words: int = 18,
) -> list[IngestChunk]:
    """Pack adjacent paragraphs into balanced ~120-190 word chunks without splitting mid-sentence."""
    out: list[IngestChunk] = []
    buf_texts: list[str] = []
    buf_words = 0
    buf_start = 0
    buf_end = 0

    def _flush() -> None:
        nonlocal buf_texts, buf_words, buf_start, buf_end
        if buf_texts:
            joined = "\n\n".join(buf_texts).strip()
            if joined:
                out.append(IngestChunk(page_num, section, buf_start, buf_end, joined))
        buf_texts = []
        buf_words = 0

    for cs, ce, para in paragraphs:
        p_clean = " ".join(para.split())
        if not p_clean:
            continue
        p_words = len(p_clean.split())

        # If one single paragraph exceeds max_words, split cleanly on sentence boundaries
        if p_words > max_words:
            _flush()
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", p_clean) if s.strip()]
            sub: list[str] = []
            sub_w = 0
            sub_lo = cs
            for s in sents:
                sw = len(s.split())
                if sub and sub_w + sw > max_words:
                    stxt = " ".join(sub).strip()
                    out.append(IngestChunk(page_num, section, sub_lo, min(ce, sub_lo + len(stxt)), stxt))
                    sub_lo = min(ce, sub_lo + len(stxt) + 1)
                    sub = [s]
                    sub_w = sw
                else:
                    sub.append(s)
                    sub_w += sw
            if sub:
                stxt = " ".join(sub).strip()
                out.append(IngestChunk(page_num, section, sub_lo, ce, stxt))
            continue

        if buf_texts and (buf_words + p_words > max_words) and buf_words >= min_words:
            _flush()
        if not buf_texts:
            buf_start = cs
        buf_texts.append(p_clean)
        buf_words += p_words
        buf_end = ce

    _flush()
    return out


def chunk_markdown(text: str, max_words: int = 190) -> list[IngestChunk]:
    """Heading-aware Markdown chunker preserving exact section titles and character spans."""
    lines = text.splitlines(keepends=True)
    headings: list[str] = []
    cur_section = "Overview"
    blocks: list[tuple[str, list[tuple[int, int, str]]]] = []
    cur_paras: list[tuple[int, int, str]] = []
    para_lines: list[str] = []
    para_start = 0
    offset = 0

    def _finish_para(end_off: int) -> None:
        nonlocal para_lines
        if para_lines:
            joined = "".join(para_lines).strip()
            if joined:
                cur_paras.append((para_start, end_off, joined))
            para_lines = []

    for line in lines:
        stripped = line.strip()
        m_h = re.match(r"^(#{1,4})\s+(.+?)\s*#*$", stripped)
        if m_h:
            _finish_para(offset)
            if cur_paras:
                blocks.append((cur_section, cur_paras))
                cur_paras = []
            lvl = len(m_h.group(1))
            htitle = m_h.group(2).strip()
            headings = headings[: lvl - 1]
            headings.append(htitle)
            cur_section = " / ".join(headings[-2:])
            offset += len(line)
            continue

        if not stripped:
            _finish_para(offset)
        else:
            if not para_lines:
                para_start = offset
            para_lines.append(line)
        offset += len(line)

    _finish_para(offset)
    if cur_paras:
        blocks.append((cur_section, cur_paras))

    chunks: list[IngestChunk] = []
    for sec_idx, (sec_name, paras) in enumerate(blocks, start=1):
        # Use logical page numbers (1 page per ~2,000 chars, or section order)
        packed = _pack_paragraphs(paras, page_num=1, section=sec_name, max_words=max_words)
        for ch in packed:
            ch.page_num = max(1, (ch.char_start // 2000) + 1)
            chunks.append(ch)
    return chunks


def chunk_plain_text(text: str, max_words: int = 190, default_section: str = "") -> list[IngestChunk]:
    """Paragraph-aligned plain text / code chunker with exact character offsets."""
    paras: list[tuple[int, int, str]] = []
    cur = 0
    for m in re.finditer(r"\r?\n\s*\r?\n+", text):
        seg = text[cur : m.start()].strip()
        if seg:
            lo = text.find(seg, cur, m.start())
            paras.append((lo, lo + len(seg), seg))
        cur = m.end()
    tail = text[cur:].strip()
    if tail:
        lo = text.find(tail, cur)
        paras.append((lo, lo + len(tail), tail))

    chunks = _pack_paragraphs(paras, page_num=1, section=default_section, max_words=max_words)
    for ch in chunks:
        ch.page_num = max(1, (ch.char_start // 2000) + 1)
    return chunks


def chunk_pdf_pages(pages: list[str], max_words: int = 190) -> list[IngestChunk]:
    """Chunk PDF pages while preserving exact 1-indexed PDF page numbers."""
    chunks: list[IngestChunk] = []
    char_cursor = 0
    for p_idx, page_txt in enumerate(pages, start=1):
        pt = page_txt.strip()
        if not pt:
            continue
        paras: list[tuple[int, int, str]] = []
        cur = 0
        for m in re.finditer(r"\r?\n\s*\r?\n+", pt):
            seg = pt[cur : m.start()].strip()
            if seg:
                lo = pt.find(seg, cur, m.start())
                paras.append((char_cursor + lo, char_cursor + lo + len(seg), seg))
            cur = m.end()
        tail = pt[cur:].strip()
        if tail:
            lo = pt.find(tail, cur)
            paras.append((char_cursor + lo, char_cursor + lo + len(tail), tail))
        page_chunks = _pack_paragraphs(paras, page_num=p_idx, section=f"p.{p_idx}", max_words=max_words)
        chunks.extend(page_chunks)
        char_cursor += len(pt) + 2
    return chunks


def load_file_chunks(
    file_path: str | Path | None = None,
    filename: str | None = None,
    raw_bytes: bytes | None = None,
    max_words: int = 190,
) -> tuple[str, list[IngestChunk], str]:
    """
    Load any supported file (`.pdf`, `.md`, `.txt`, code) from disk or raw bytes.
    Returns `(title, chunks, parser_used)`.
    """
    p = Path(file_path) if file_path is not None else None
    name = filename or (p.name if p is not None else "document.txt")
    ext = Path(name).suffix.lower()

    if ext == ".pdf":
        pages, backend = extract_pdf_pages(pdf_path=p, pdf_bytes=raw_bytes)
        chunks = chunk_pdf_pages(pages, max_words=max_words)
        return name, chunks, backend

    data = raw_bytes if raw_bytes is not None else (p.read_bytes() if p is not None else b"")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("latin-1", errors="replace")

    if ext in (".md", ".markdown"):
        return name, chunk_markdown(text, max_words=max_words), "markdown"
    return name, chunk_plain_text(text, max_words=max_words), "plaintext"


def iter_ingestible_paths(target: str | Path) -> Iterable[Path]:
    """Yield one file or recursively yield all supported files inside a directory."""
    p = Path(target).expanduser()
    if p.is_file():
        yield p
        return
    if p.is_dir():
        for child in sorted(p.rglob("*")):
            if child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS:
                if any(part.startswith(".") for part in child.relative_to(p).parts):
                    continue
                yield child
