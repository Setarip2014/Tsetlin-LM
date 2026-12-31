#!/usr/bin/env python3
"""
adaptor_bridge.py — Zero-Copy ctypes Bridge to Strictly 0-FP libadaptor_core (.so / .dylib)
                    + Drift-Free Orthogonal Binary Address Projection (Top-64 of 1024 = 128 B)
                    + INT8 Neural KV Payload Pack/Unpack.
"""

from __future__ import annotations

import ctypes
import hashlib
import platform
import re
import subprocess
from pathlib import Path
from typing import Sequence

import numpy as np
import torch


# Feedback bitflags matching adaptor_core.c
AD_FB_SHOULD_WRITE = 0x01
AD_FB_VETO_FIRED   = 0x02
AD_FB_HELPFUL      = 0x04
AD_FB_HARMFUL      = 0x08

AD_WORDS_U64 = 16
AD_N_BITS    = 1024
AD_K_ACTIVE  = 64
AD_MAX_TOPK  = 32


class AdaptStatsC(ctypes.Structure):
    _fields_ = [
        ("n_slots",           ctypes.c_uint64),
        ("n_active",          ctypes.c_uint64),
        ("n_retracted",       ctypes.c_uint64),
        ("capacity",          ctypes.c_uint64),
        ("kv_bytes_per_slot", ctypes.c_uint64),
        ("key_index_bytes",   ctypes.c_uint64),
        ("total_arena_bytes", ctypes.c_uint64),
        ("queries",           ctypes.c_uint64),
        ("total_query_ns",    ctypes.c_uint64),
        ("last_query_ns",     ctypes.c_uint64),
        ("gate_open_count",   ctypes.c_uint64),
        ("gate_close_count",  ctypes.c_uint64),
        ("helpful_count",     ctypes.c_uint64),
        ("harmful_count",     ctypes.c_uint64),
        ("neutral_count",     ctypes.c_uint64),
        ("writes_count",      ctypes.c_uint64),
        ("dedup_hits",        ctypes.c_uint64),
        ("vetoes_count",      ctypes.c_uint64),
        ("last_gate_vote",          ctypes.c_int32),
        ("last_beta_q4",            ctypes.c_int32),
        ("lsh_index_bytes",         ctypes.c_uint64),
        ("last_candidates_scanned", ctypes.c_uint64),
        ("lsh_active",              ctypes.c_uint32),
        ("lsh_threshold",           ctypes.c_uint32),
    ]


class AdaptQueryDiagC(ctypes.Structure):
    _fields_ = [
        ("top1_pop",            ctypes.c_int32),
        ("top2_pop",            ctypes.c_int32),
        ("top8_pop",            ctypes.c_int32),
        ("margin",              ctypes.c_int32),
        ("peak",                ctypes.c_int32),
        ("n_cand",              ctypes.c_int32),
        ("n_ret",               ctypes.c_int32),
        ("gate_vote",           ctypes.c_int32),
        ("eff_gate_vote",       ctypes.c_int32),
        ("beta_q4",             ctypes.c_int32),
        ("gate_branch",         ctypes.c_int32),
        ("top1_utility",        ctypes.c_int32),
        ("top1_id",             ctypes.c_uint32),
        ("top1_episode_id",     ctypes.c_uint32),
        ("top1_tok_id",         ctypes.c_uint32),
        ("isolated_episode_id", ctypes.c_uint32),
        ("top1_flags",          ctypes.c_uint16),
        ("top1_session_id",     ctypes.c_uint16),
        ("top1_active",         ctypes.c_uint8),
        ("pad",                 ctypes.c_uint8 * 3),
        ("gate_pos_updates",    ctypes.c_uint64),
        ("gate_neg_updates",    ctypes.c_uint64),
    ]


def load_adaptor_lib(lib_dir: Path | None = None) -> ctypes.CDLL:
    here = lib_dir or Path(__file__).resolve().parent
    is_mac = platform.system() == "Darwin"
    lib_name = "libadaptor_core.dylib" if is_mac else "libadaptor_core.so"
    lib_path = here / lib_name
    if not lib_path.exists():
        src = here / "adaptor_core.c"
        cc = "clang" if is_mac else "gcc"
        arch = "-mcpu=native" if is_mac else "-march=native"
        cmd = [
            cc, "-O3", "-std=c99", "-Wall", "-Wextra", "-Werror",
            arch, "-shared", "-fPIC", str(src), "-o", str(lib_path),
        ]
        subprocess.run(cmd, check=True)

    lib = ctypes.CDLL(str(lib_path))

    lib.adaptor_create.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64]
    lib.adaptor_create.restype = ctypes.c_void_p

    lib.adaptor_destroy.argtypes = [ctypes.c_void_p]
    lib.adaptor_destroy.restype = None

    lib.adaptor_set_lsh.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.adaptor_set_lsh.restype = None

    lib.adaptor_set_episode.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.adaptor_set_episode.restype = None

    lib.adaptor_set_episode_isolation.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.adaptor_set_episode_isolation.restype = None

    lib.adaptor_set_slot_tok.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    lib.adaptor_set_slot_tok.restype = None

    lib.adaptor_set_gate_floors.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
    lib.adaptor_set_gate_floors.restype = None

    lib.adaptor_set_target_tok.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.adaptor_set_target_tok.restype = None

    lib.adaptor_last_query_diag.argtypes = [ctypes.c_void_p, ctypes.POINTER(AdaptQueryDiagC)]
    lib.adaptor_last_query_diag.restype = None

    lib.adaptor_slot_info.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_uint16),
    ]
    lib.adaptor_slot_info.restype = ctypes.c_int

    lib.adaptor_reset_bank.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.adaptor_reset_bank.restype = None

    lib.adaptor_configure.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_uint16,
    ]
    lib.adaptor_configure.restype = None

    lib.adaptor_set_session.argtypes = [ctypes.c_void_p, ctypes.c_uint16]
    lib.adaptor_set_session.restype = None

    lib.adaptor_retract_slot.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.adaptor_retract_slot.restype = None

    lib.adaptor_retract_entity.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    lib.adaptor_retract_entity.restype = ctypes.c_int

    lib.adaptor_query.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.adaptor_query.restype = ctypes.c_int

    lib.adaptor_feedback.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.adaptor_feedback.restype = ctypes.c_int

    lib.adaptor_write.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int,
    ]
    lib.adaptor_write.restype = ctypes.c_uint32

    lib.adaptor_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(AdaptStatsC)]
    lib.adaptor_stats.restype = None

    lib.adaptor_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.adaptor_save.restype = ctypes.c_int

    lib.adaptor_load.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.adaptor_load.restype = ctypes.c_int

    lib.adaptor_set_write_provenance.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.adaptor_set_write_provenance.restype = None

    lib.adaptor_set_query_acl.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int32,
    ]
    lib.adaptor_set_query_acl.restype = None

    lib.adaptor_get_slot_provenance.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.adaptor_get_slot_provenance.restype = ctypes.c_int

    lib.adaptor_retract_doc.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.adaptor_retract_doc.restype = ctypes.c_int

    lib.adaptor_retract_episode.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.adaptor_retract_episode.restype = ctypes.c_int

    lib.adaptor_last_top_episodes.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.adaptor_last_top_episodes.restype = ctypes.c_int

    return lib


def fnv1a_32(text: str) -> int:
    h = 2166136261
    for b in text.strip().lower().encode("utf-8"):
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h if h != 0 else 1


class DriftFreeAddressor:
    """
    Deterministic, frozen orthogonal projection P in R^{1024 x d} producing sparse
    64-of-1024 binary addresses (128 B = 16 x uint64) from tapped hidden state h_l.

    Because both the Transformer backbone and P are strictly frozen, an address written
    months ago remains permanently aligned with queries computed today.
    """

    def __init__(self, d_model: int, seed: int = 20261226, device: torch.device | str = "cpu"):
        self.d_model = int(d_model)
        self.seed = int(seed)
        self.device = torch.device(device)
        rng = np.random.default_rng(self.seed)

        # Build [1024, d_model] from stacked orthogonal QR blocks for maximum isotropy
        rows = []
        rem = AD_N_BITS
        while rem > 0:
            blk = min(rem, self.d_model)
            g = rng.standard_normal((self.d_model, self.d_model), dtype=np.float32)
            q, _ = np.linalg.qr(g)
            # Random sign flip per row for uniform spherical symmetry
            signs = rng.choice([-1.0, 1.0], size=(blk, 1)).astype(np.float32)
            rows.append((q[:blk, :] * signs).astype(np.float32))
            rem -= blk
        P_np = np.concatenate(rows, axis=0)  # [1024, d_model]
        # Store transposed [d_model, 1024] for contiguous single matmul
        self.P_t = torch.from_numpy(P_np.T.copy()).to(self.device)
        self.P_hash = hashlib.sha256(P_np.tobytes()).hexdigest()[:16]

    @torch.no_grad()
    def encode(self, h: torch.Tensor) -> np.ndarray:
        """
        h: 1D tensor [d_model] (or [1, d_model]).
        Returns contiguous np.ndarray of shape (16,) dtype uint64 with exactly 64 bits set.
        """
        v = h.detach().reshape(-1).float()
        if v.device != self.P_t.device:
            v = v.to(self.P_t.device)
        v = v / (v.norm() + 1e-6)
        proj = torch.matmul(v, self.P_t)  # [1024]
        idx = torch.topk(proj, AD_K_ACTIVE, sorted=False).indices.cpu().numpy()
        out = np.zeros(AD_WORDS_U64, dtype=np.uint64)
        for bit in idx:
            b = int(bit)
            out[b >> 6] |= (np.uint64(1) << np.uint64(b & 63))
        return out


_HYBRID_STOPWORDS = frozenset({
    # Standard closed-class 1/2-letter English function words (uppercase acronyms like US/UK/AI/OS are preserved)
    "a", "an", "is", "am", "in", "on", "at", "to", "of", "by", "as", "or", "be", "it",
    "if", "up", "no", "so", "we", "me", "my", "he", "do", "go", "us",
    # Closed-class 3+ letter English function words, pronouns, auxiliaries, prepositions, quantifiers
    "the", "and", "for", "with", "that", "this", "these", "those", "from", "into", "onto",
    "about", "over", "under", "above", "below", "what", "which", "where", "when", "who",
    "whom", "whose", "how", "why", "does", "did", "done", "doing", "was", "were", "are",
    "been", "being", "has", "have", "had", "having", "will", "would", "could", "should",
    "can", "may", "might", "must", "shall", "our", "ours", "your", "yours", "their", "theirs",
    "his", "her", "hers", "its", "mine", "they", "them", "she", "him", "you", "not", "but",
    "nor", "yet", "also", "too", "very", "just", "really", "actually", "still", "now", "then",
    "than", "there", "here", "some", "any", "all", "each", "every", "both", "few", "much",
    "many", "more", "most", "other", "another", "such", "only", "own", "same", "one", "two",
    "out", "off", "down", "back", "again", "once", "after", "before", "while", "during",
    "between", "through", "against", "without", "within", "along", "across", "around",
    "behind", "beyond", "near", "even", "because", "since", "until", "unless", "although",
    "though", "whether", "however", "therefore", "like", "way",
    "please", "tell", "told", "remind", "know", "known", "say", "said",
    "hey", "well", "okay", "hello", "thanks", "thank", "note", "recall", "update",
    "quick", "currently", "using", "used", "uses", "use", "get", "got", "make",
    "made", "take", "took", "give", "gave", "put", "set", "let", "see", "saw", "seen",
    "went", "gone", "came", "come", "going", "need", "needs", "needed", "want", "wants",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "june", "july", "august",
    "september", "october", "november", "december", "spring", "summer", "autumn", "winter",
    "today", "yesterday", "tomorrow", "morning", "evening", "night", "midnight",
    "week", "weekly", "month", "monthly", "quarter", "quarterly", "annual", "annually",
})
_TOK_RE = re.compile(r"[A-Za-z0-9]+")


def _splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def _hash_str64(s: str) -> int:
    h = 14695981039346656037
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return _splitmix64(h)


def _light_stem(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    elif len(w) > 4 and w.endswith("es"):
        w = w[:-2]
    elif len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    if len(w) >= 4 and w.endswith("e") and not w.endswith(("ee", "ye", "oe", "le")):
        w = w[:-1]
    return w


class DualBandHybridAddressor:
    """
    v5 Dual-Band Hybrid 128-Byte (<=64-of-1024) Binary Addressor for Messy Paraphrases,
    Synonyms, Unstructured Chat, and Huge Document Libraries:
      - Band 0 (bits   0..511, 28 active bits): Frozen orthogonal QR projection of
        salience-weighted mid-layer Transformer semantics (handles synonyms & heavy paraphrases).
      - Band 1 (bits 512..1023, <=36 active bits): Pure-integer Disjunctive Per-Term Bloom
        filter weighted by entity/identifier salience (guarantees zero additive dilution of
        rare proper nouns, codes, and technical terms inside long messy chunks!).
    Total active bits <= 28 + 36 = 64 == AD_K_ACTIVE, so 100% of BOTH Semantic and Bloom bits
    participate natively in adaptor_core.c's 0-FP 2-Level MinHash LSH, ACL guard, GateTM,
    RouteTM, and VetoTM with zero truncation!
    """

    BAND0_K = 24
    BAND1_MAX_K = 40

    def __init__(self, d_model: int, seed: int = 20261228, device: torch.device | str = "cpu"):
        self.d_model = int(d_model)
        self.seed = int(seed)
        self.device = torch.device(device)
        self.doc_freq: dict[str, int] = {}
        self.n_docs: int = 0
        rng = np.random.default_rng(self.seed)

        rows = []
        rem = 512
        while rem > 0:
            blk = min(rem, self.d_model)
            g = rng.standard_normal((self.d_model, self.d_model), dtype=np.float32)
            q, _ = np.linalg.qr(g)
            signs = rng.choice([-1.0, 1.0], size=(blk, 1)).astype(np.float32)
            rows.append((q[:blk, :] * signs).astype(np.float32))
            rem -= blk
        P_np = np.concatenate(rows, axis=0)  # [512, d_model]
        self.P_sem_t = torch.from_numpy(P_np.T.copy()).to(self.device)  # [d_model, 512]
        self.P_hash = hashlib.sha256(P_np.tobytes()).hexdigest()[:16]

    def reset_df(self) -> None:
        self.doc_freq.clear()
        self.n_docs = 0

    def load_df(self, df_map: dict[str, int], n_docs: int) -> None:
        self.doc_freq = {str(k): int(v) for k, v in df_map.items()}
        self.n_docs = int(n_docs)

    @staticmethod
    def extract_stems(text: str) -> set[str]:
        stems: set[str] = set()
        for m in _TOK_RE.finditer(text):
            raw = m.group(0)
            if len(raw) < 2 and not raw.isdigit():
                continue
            low = raw.lower()
            if len(raw) == 2 and raw.isupper():
                stems.add(low)
                continue
            if low in _HYBRID_STOPWORDS:
                continue
            stems.add(_light_stem(low))
        return stems

    def observe_doc(self, text: str) -> set[str]:
        """Update pure-integer online corpus document frequency (0 FP)."""
        stems = self.extract_stems(text)
        self.n_docs += 1
        for s in stems:
            self.doc_freq[s] = self.doc_freq.get(s, 0) + 1
        return stems

    @staticmethod
    def _term_bits(stem: str, k: int) -> list[int]:
        """Deterministic prefix-consistent sequence of `k` unique bit indices in [0..511]."""
        h = _hash_str64("W:" + stem)
        bits: list[int] = []
        seen: set[int] = set()
        while len(bits) < k:
            h = _splitmix64(h)
            b = int(h & 511)
            if b not in seen:
                seen.add(b)
                bits.append(b)
        return bits

    @classmethod
    def encode_lexical_512(
        cls,
        text: str,
        extra_weights: dict[str, int] | None = None,
        df_map: dict[str, int] | None = None,
        n_docs: int = 0,
    ) -> np.ndarray:
        """
        Pure-integer Online-IDF Unified-Salience Disjunctive Bloom filter in [0..511] (<=40 bits).
        Ranks ALL content stems (proper nouns, acronyms, numbers, and rare lowercase words alike)
        on one integer IDF + salience scale so long multi-entity Wikipedia paragraphs and
        lowercase everyday chat never drop rare terms (`1973`, `oil`, `ctenophora`, `degree`, `commute`).
        """
        stem_prior: dict[str, int] = {}
        stem_tf: dict[str, int] = {}
        for m in _TOK_RE.finditer(text):
            raw = m.group(0)
            if len(raw) < 2 and not raw.isdigit():
                continue
            low = raw.lower()
            is_acr = (len(raw) == 2 and raw.isupper())
            if (not is_acr) and (low in _HYBRID_STOPWORDS):
                continue

            pos = m.start()
            j = pos - 1
            while j >= 0 and text[j] in " \t\"'([":
                j -= 1
            at_sent_start = (j < 0) or (text[j] in ".!?\n")

            has_digit = any(c.isdigit() for c in raw)
            has_inner_cap = any(c.isupper() for c in raw[1:])
            is_mid_cap = raw[0].isupper() and (not at_sent_start)
            is_start_cap = raw[0].isupper() and at_sent_start and len(raw) >= 5
            stem = low if is_acr else _light_stem(low)

            if has_digit or has_inner_cap or is_acr:
                prior = 5
            elif is_mid_cap or is_start_cap:
                prior = 4
            elif len(stem) >= 7:
                prior = 3
            elif len(stem) >= 5:
                prior = 2
            else:
                prior = 1

            if extra_weights and low in extra_weights:
                prior += int(extra_weights[low])
            if prior > stem_prior.get(stem, -1):
                stem_prior[stem] = prior
            stem_tf[stem] = stem_tf.get(stem, 0) + 1

        out = np.zeros(8, dtype=np.uint64)
        if not stem_prior:
            for b in cls._term_bits("RAW:" + text.strip().lower(), 16):
                out[b >> 6] |= (np.uint64(1) << np.uint64(b & 63))
            return out

        # Unified pure-integer salience = Online IDF (via bit_length, 0 FP) + lexical prior + TF boost
        scores: dict[str, int] = {}
        use_idf = (df_map is not None) and (n_docs >= 6)
        for s, prior in stem_prior.items():
            tf_b = 2 if stem_tf.get(s, 1) >= 2 else 0
            if use_idf:
                df = int(df_map.get(s, 0))
                if n_docs >= 20 and df * 2 > n_docs:
                    # Genuine corpus boilerplate (>50% of chunks across >=20 chunks) gets suppressed
                    scores[s] = -10
                    continue
                eff_df = df if df > 0 else 1
                ratio = ((n_docs + 2) * 8) // (eff_df + 1)
                idf_pts = ratio.bit_length() * 2
                scores[s] = idf_pts + prior + tf_b
            else:
                scores[s] = prior * 2 + tf_b

        ranked = sorted(
            stem_prior.keys(),
            key=lambda s: (-scores[s], -stem_tf.get(s, 1), -len(s), s),
        )

        chosen: set[int] = set()

        def _add_term(stem: str, k_want: int) -> None:
            for b in cls._term_bits(stem, k_want):
                if len(chosen) >= cls.BAND1_MAX_K:
                    break
                chosen.add(b)

        n_u = len(ranked)
        if n_u == 1:
            _add_term(ranked[0], 14)
        elif n_u == 2:
            _add_term(ranked[0], 12)
            _add_term(ranked[1], 10)
        elif n_u == 3:
            _add_term(ranked[0], 11)
            _add_term(ranked[1], 9)
            _add_term(ranked[2], 7)
        elif n_u == 4:
            _add_term(ranked[0], 11)
            _add_term(ranked[1], 9)
            _add_term(ranked[2], 6)
            _add_term(ranked[3], 6)
        elif n_u == 5:
            _add_term(ranked[0], 10)
            _add_term(ranked[1], 9)
            _add_term(ranked[2], 6)
            _add_term(ranked[3], 5)
            _add_term(ranked[4], 5)
        else:
            # Smooth IDF-ranked decay: top-2 rarest terms keep 10/9b for single-entity synonym recall
            # while packing 8+ distinct top-IDF stems cleanly inside <=40 bits!
            ks = (10, 9, 6, 5, 4, 2, 2, 2)
            for idx_s, s in enumerate(ranked):
                if len(chosen) >= cls.BAND1_MAX_K:
                    break
                if scores[s] < 0 and idx_s >= 2:
                    break
                _add_term(s, ks[idx_s] if idx_s < len(ks) else 2)

        for b in chosen:
            out[b >> 6] |= (np.uint64(1) << np.uint64(b & 63))
        return out

    @torch.no_grad()
    def encode(
        self,
        h_sem: torch.Tensor,
        text: str,
        extra_weights: dict[str, int] | None = None,
    ) -> np.ndarray:
        """
        Combines 24-of-512 Band-0 (mid-layer semantic) + <=40-of-512 Band-1 (Online-IDF Bloom)
        into a contiguous uint64[16] (128 B, strictly <=64 active bits of 1024).
        """
        v = h_sem.detach().reshape(-1).float()
        if v.device != self.P_sem_t.device:
            v = v.to(self.P_sem_t.device)
        v = v / (v.norm() + 1e-6)
        proj = torch.matmul(v, self.P_sem_t)  # [512]
        idx0 = torch.topk(proj, self.BAND0_K, sorted=False).indices.cpu().numpy()

        out = np.zeros(AD_WORDS_U64, dtype=np.uint64)
        for bit in idx0:
            b = int(bit)
            out[b >> 6] |= (np.uint64(1) << np.uint64(b & 63))
        out[8:16] = self.encode_lexical_512(
            text, extra_weights=extra_weights, df_map=self.doc_freq, n_docs=self.n_docs,
        )
        return out


class KVQuantizer:
    """
    Symmetric per-vector INT8 + FP16-scale codec for (K_pre_rope, V_adapt) across n_taps layers.
    Stored as raw bytes inside adaptor_core.c's cold kv_slab (0 FP inside C!).
    Layout per tapped layer:
      [k_scale_f16 (2 B) | v_scale_f16 (2 B) | k_int8 (d_kv B) | v_int8 (d_kv B)]
    """

    def __init__(self, n_taps: int, n_kv_heads: int, head_dim: int):
        self.n_taps = int(n_taps)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.d_kv = self.n_kv_heads * self.head_dim
        self.per_tap_bytes = 4 + 2 * self.d_kv
        self.slot_bytes = self.n_taps * self.per_tap_bytes

    def pack(self, kv_list: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> np.ndarray:
        """
        kv_list: list of length n_taps of (k_pre, v_raw), each shape [n_kv_heads, head_dim] or [d_kv].
        Returns contiguous uint8 array of length slot_bytes.
        """
        buf = np.empty(self.slot_bytes, dtype=np.uint8)
        off = 0
        for k_t, v_t in kv_list:
            k_np = k_t.detach().float().cpu().reshape(self.d_kv).numpy()
            v_np = v_t.detach().float().cpu().reshape(self.d_kv).numpy()
            sk = float(np.max(np.abs(k_np))) / 127.0
            sv = float(np.max(np.abs(v_np))) / 127.0
            if sk < 1e-7:
                sk = 1e-7
            if sv < 1e-7:
                sv = 1e-7
            sk16 = np.float16(sk)
            sv16 = np.float16(sv)
            kq = np.clip(np.rint(k_np / float(sk16)), -127, 127).astype(np.int8)
            vq = np.clip(np.rint(v_np / float(sv16)), -127, 127).astype(np.int8)

            buf[off : off + 2] = np.frombuffer(sk16.tobytes(), dtype=np.uint8)
            buf[off + 2 : off + 4] = np.frombuffer(sv16.tobytes(), dtype=np.uint8)
            buf[off + 4 : off + 4 + self.d_kv] = kq.view(np.uint8)
            buf[off + 4 + self.d_kv : off + self.per_tap_bytes] = vq.view(np.uint8)
            off += self.per_tap_bytes
        return buf

    def unpack_batch(
        self,
        raw_buf: np.ndarray,
        n_ret: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """
        raw_buf: uint8 buffer of size >= n_ret * slot_bytes.
        Returns list of length n_taps of (K_pre, V_raw), each [1, n_kv_heads, n_ret, head_dim].
        """
        if n_ret <= 0:
            return []
        view = raw_buf[: n_ret * self.slot_bytes].reshape(n_ret, self.n_taps, self.per_tap_bytes)
        out: list[tuple[torch.Tensor, torch.Tensor]] = []
        for t in range(self.n_taps):
            sl = view[:, t, :]  # [n_ret, per_tap_bytes]
            sk = np.ascontiguousarray(sl[:, 0:2]).view(np.float16).astype(np.float32)  # [n_ret, 1]
            sv = np.ascontiguousarray(sl[:, 2:4]).view(np.float16).astype(np.float32)  # [n_ret, 1]
            kq = sl[:, 4 : 4 + self.d_kv].view(np.int8).astype(np.float32) * sk
            vq = sl[:, 4 + self.d_kv : self.per_tap_bytes].view(np.int8).astype(np.float32) * sv
            # Shape -> [1, n_kv_heads, n_ret, head_dim]
            k_ten = torch.from_numpy(
                kq.reshape(n_ret, self.n_kv_heads, self.head_dim).transpose(1, 0, 2).copy()
            ).unsqueeze(0).to(device=device, dtype=dtype)
            v_ten = torch.from_numpy(
                vq.reshape(n_ret, self.n_kv_heads, self.head_dim).transpose(1, 0, 2).copy()
            ).unsqueeze(0).to(device=device, dtype=dtype)
            out.append((k_ten, v_ten))
        return out


class AdaptorCoreBridge:
    """High-speed zero-copy Python wrapper around libadaptor_core.so / .dylib."""

    def __init__(
        self,
        kv_bytes_per_slot: int,
        initial_cap: int = 2048,
        seed: int = 20261226,
        top_k: int = 12,
        lib: ctypes.CDLL | None = None,
    ):
        self.lib = lib or load_adaptor_lib()
        self.kv_bytes = int(kv_bytes_per_slot)
        self.top_k = min(AD_MAX_TOPK, max(1, int(top_k)))
        self.ptr = self.lib.adaptor_create(self.kv_bytes, int(initial_cap), int(seed))
        if not self.ptr:
            raise MemoryError("adaptor_create failed")

        # Preallocated scratch buffers (zero heap allocation in hot decode loop)
        self._out_ids = np.zeros(AD_MAX_TOPK, dtype=np.uint32)
        self._out_scores = np.zeros(AD_MAX_TOPK, dtype=np.int32)
        self._out_delta = np.zeros(AD_MAX_TOPK, dtype=np.int16)
        self._out_kv = np.zeros(AD_MAX_TOPK * max(1, self.kv_bytes), dtype=np.uint8)
        self._beta_q4 = ctypes.c_int16(0)
        self._top1_pop = ctypes.c_int32(0)

    def configure(
        self,
        learn_gate: int = -1,
        learn_route: int = -1,
        veto_enabled: int = -1,
        static_beta: float | None = None,
        min_pop: int = -1,
        tau_write: float | None = None,
        conflict_pop: int = -1,
        conflict_harm: float | None = None,
        session_id: int = 0,
    ) -> None:
        sb_q4 = int(round(static_beta * 16.0)) if static_beta is not None else -1000
        tw_q8 = int(round(tau_write * 256.0)) if tau_write is not None else -1
        ch_q8 = int(round(conflict_harm * 256.0)) if conflict_harm is not None else -1
        self.lib.adaptor_configure(
            self.ptr,
            int(learn_gate), int(learn_route), int(veto_enabled),
            int(sb_q4), int(min_pop), int(tw_q8),
            int(conflict_pop), int(ch_q8), int(session_id),
        )

    def set_session(self, session_id: int) -> None:
        self.lib.adaptor_set_session(self.ptr, int(session_id))

    def reset_bank(self, reset_controllers: bool = False) -> None:
        self.lib.adaptor_reset_bank(self.ptr, 1 if reset_controllers else 0)

    def query(self, b_l: np.ndarray, top_k: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int]:
        """
        Returns (slot_ids[n_ret], scores[n_ret], delta_bias[n_ret] float, raw_kv_buf, beta_gate float, top1_pop int).
        """
        k = self.top_k if top_k is None else min(AD_MAX_TOPK, int(top_k))
        b_c = np.ascontiguousarray(b_l, dtype=np.uint64)
        n_ret = self.lib.adaptor_query(
            self.ptr,
            b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            k,
            self._out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            self._out_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._out_delta.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            self._out_kv.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(self._beta_q4),
            ctypes.byref(self._top1_pop),
        )
        beta = float(self._beta_q4.value) / 16.0
        top1_pop = int(self._top1_pop.value)
        if n_ret <= 0:
            return (
                self._out_ids[:0],
                self._out_scores[:0],
                np.zeros(0, dtype=np.float32),
                self._out_kv[:0],
                beta,
                top1_pop,
            )
        delta_f = self._out_delta[:n_ret].astype(np.float32) / 16.0
        return (
            self._out_ids[:n_ret].copy(),
            self._out_scores[:n_ret].copy(),
            delta_f,
            self._out_kv[: n_ret * self.kv_bytes],
            beta,
            top1_pop,
        )

    def feedback(
        self,
        b_l: np.ndarray,
        ret_ids: np.ndarray,
        top1_pop: int,
        nll_base: float,
        nll_adapt: float,
        entity_hash: int = 0,
        rel_hash: int = 0,
        target_tok_id: int = 0,
    ) -> int:
        b_c = np.ascontiguousarray(b_l, dtype=np.uint64)
        ids_c = np.ascontiguousarray(ret_ids, dtype=np.uint32)
        n_ret = int(len(ids_c))
        ids_ptr = ids_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if n_ret > 0 else None
        nb_q8 = max(0, min(65535, int(round(nll_base * 256.0))))
        na_q8 = max(0, min(65535, int(round(nll_adapt * 256.0))))
        if target_tok_id:
            self.lib.adaptor_set_target_tok(self.ptr, int(target_tok_id) & 0xFFFFFFFF)
        return int(self.lib.adaptor_feedback(
            self.ptr,
            b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ids_ptr,
            n_ret,
            int(top1_pop),
            nb_q8,
            na_q8,
            int(entity_hash) & 0xFFFFFFFF,
            int(rel_hash) & 0xFFFFFFFF,
        ))

    def write(
        self,
        b_l: np.ndarray,
        kv_payload: np.ndarray,
        entity_hash: int = 0,
        rel_hash: int = 0,
        force_retract: bool = False,
        tok_id: int = 0,
    ) -> int:
        b_c = np.ascontiguousarray(b_l, dtype=np.uint64)
        kv_c = np.ascontiguousarray(kv_payload, dtype=np.uint8)
        sid = self.lib.adaptor_write(
            self.ptr,
            b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            kv_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(entity_hash) & 0xFFFFFFFF,
            int(rel_hash) & 0xFFFFFFFF,
            1 if force_retract else 0,
        )
        sid_i = int(sid)
        if tok_id and sid_i != 0xFFFFFFFF:
            self.lib.adaptor_set_slot_tok(self.ptr, sid_i, int(tok_id) & 0xFFFFFFFF)
        return sid_i

    def set_episode(self, episode_id: int) -> None:
        ep = int(episode_id) & 0xFFFFFFFF
        self._cur_episode = ep
        if ep > getattr(self, "_max_episode", 0):
            self._max_episode = ep
        self.lib.adaptor_set_episode(self.ptr, ep)

    def next_episode(self) -> int:
        nxt = getattr(self, "_max_episode", 0) + 1
        self.set_episode(nxt)
        return nxt

    def set_episode_isolation(self, enabled: bool) -> None:
        self.lib.adaptor_set_episode_isolation(self.ptr, 1 if enabled else 0)

    def set_slot_tok(self, slot_id: int, tok_id: int) -> None:
        self.lib.adaptor_set_slot_tok(self.ptr, int(slot_id), int(tok_id) & 0xFFFFFFFF)

    def set_gate_floors(self, open_pop: int, peak_floor: int) -> None:
        self.lib.adaptor_set_gate_floors(self.ptr, int(open_pop), int(peak_floor))

    def last_query_diag(self) -> dict:
        d = AdaptQueryDiagC()
        self.lib.adaptor_last_query_diag(self.ptr, ctypes.byref(d))
        branch_names = {0: "static", 1: "cold_start", 2: "learned"}
        return {
            "top1_pop": int(d.top1_pop),
            "top2_pop": int(d.top2_pop),
            "top8_pop": int(d.top8_pop),
            "margin": int(d.margin),
            "peak": int(d.peak),
            "n_cand": int(d.n_cand),
            "n_ret": int(d.n_ret),
            "gate_vote": int(d.gate_vote),
            "eff_gate_vote": int(d.eff_gate_vote),
            "beta": round(float(d.beta_q4) / 16.0, 3),
            "gate_branch": branch_names.get(int(d.gate_branch), str(d.gate_branch)),
            "gate_pos_updates": int(d.gate_pos_updates),
            "gate_neg_updates": int(d.gate_neg_updates),
            "top1_id": int(d.top1_id),
            "top1_episode_id": int(d.top1_episode_id),
            "top1_tok_id": int(d.top1_tok_id),
            "top1_active": bool(d.top1_active),
            "top1_flags": int(d.top1_flags),
            "top1_utility": int(d.top1_utility),
            "top1_session_id": int(d.top1_session_id),
            "isolated_episode_id": int(d.isolated_episode_id),
        }

    def slot_info(self, slot_id: int) -> dict | None:
        act = ctypes.c_uint8(0)
        flg = ctypes.c_uint16(0)
        ep = ctypes.c_uint32(0)
        tk = ctypes.c_uint32(0)
        ut = ctypes.c_int16(0)
        ss = ctypes.c_uint16(0)
        rc = self.lib.adaptor_slot_info(
            self.ptr, int(slot_id),
            ctypes.byref(act), ctypes.byref(flg), ctypes.byref(ep),
            ctypes.byref(tk), ctypes.byref(ut), ctypes.byref(ss),
        )
        if rc != 0:
            return None
        return {
            "slot_id": int(slot_id),
            "active": bool(act.value),
            "flags": int(flg.value),
            "episode_id": int(ep.value),
            "tok_id": int(tk.value),
            "utility": int(ut.value),
            "session_id": int(ss.value),
        }

    def retract_slot(self, slot_id: int) -> None:
        self.lib.adaptor_retract_slot(self.ptr, int(slot_id))

    def retract_entity(self, entity: str, relation: str = "") -> int:
        return int(self.lib.adaptor_retract_entity(
            self.ptr, fnv1a_32(entity), fnv1a_32(relation) if relation else 0
        ))

    def set_write_provenance(
        self, tenant_id: int = 0, acl_mask: int = 0, doc_id: int = 0, page_num: int = 0
    ) -> None:
        self.lib.adaptor_set_write_provenance(
            self.ptr,
            int(tenant_id) & 0xFFFFFFFF,
            int(acl_mask) & 0xFFFFFFFFFFFFFFFF,
            int(doc_id) & 0xFFFFF,
            int(page_num) & 0xFFF,
        )

    def set_query_acl(
        self, tenant_id: int = 0, user_role_mask: int = 0xFFFFFFFFFFFFFFFF, enforce: bool = True
    ) -> None:
        self.lib.adaptor_set_query_acl(
            self.ptr,
            int(tenant_id) & 0xFFFFFFFF,
            int(user_role_mask) & 0xFFFFFFFFFFFFFFFF,
            1 if enforce else 0,
        )

    def get_slot_provenance(self, slot_id: int) -> dict | None:
        tid = ctypes.c_uint32(0)
        acl = ctypes.c_uint64(0)
        doc = ctypes.c_uint32(0)
        pg = ctypes.c_uint32(0)
        ep = ctypes.c_uint32(0)
        rc = self.lib.adaptor_get_slot_provenance(
            self.ptr, int(slot_id),
            ctypes.byref(tid), ctypes.byref(acl), ctypes.byref(doc),
            ctypes.byref(pg), ctypes.byref(ep),
        )
        if rc != 0:
            return None
        return {
            "slot_id": int(slot_id),
            "tenant_id": int(tid.value),
            "acl_mask": int(acl.value),
            "doc_id": int(doc.value),
            "page_num": int(pg.value),
            "episode_id": int(ep.value),
        }

    def retract_doc(self, doc_id: int) -> int:
        return int(self.lib.adaptor_retract_doc(self.ptr, int(doc_id) & 0xFFFFF))

    def retract_episode(self, episode_id: int) -> int:
        return int(self.lib.adaptor_retract_episode(self.ptr, int(episode_id) & 0xFFFFFFFF))

    def last_top_episodes(self, max_eps: int = 4) -> list[dict]:
        m = max(1, min(8, int(max_eps)))
        eps = np.zeros(m, dtype=np.uint32)
        pops = np.zeros(m, dtype=np.int32)
        scores = np.zeros(m, dtype=np.int32)
        sids = np.zeros(m, dtype=np.uint32)
        docs = np.zeros(m, dtype=np.uint32)
        pages = np.zeros(m, dtype=np.uint32)
        n = int(self.lib.adaptor_last_top_episodes(
            self.ptr, m,
            eps.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            pops.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            scores.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            sids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            docs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            pages.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        ))
        return [
            {
                "episode_id": int(eps[i]),
                "pop": int(pops[i]),
                "score": int(scores[i]),
                "slot_id": int(sids[i]),
                "doc_id": int(docs[i]),
                "page_num": int(pages[i]),
            }
            for i in range(n)
        ]

    def stats(self) -> dict:
        st = AdaptStatsC()
        self.lib.adaptor_stats(self.ptr, ctypes.byref(st))
        avg_us = (float(st.total_query_ns) / max(1, int(st.queries))) / 1000.0
        return {
            "n_slots": int(st.n_slots),
            "n_active": int(st.n_active),
            "n_retracted": int(st.n_retracted),
            "capacity": int(st.capacity),
            "kv_bytes_per_slot": int(st.kv_bytes_per_slot),
            "key_index_bytes": int(st.key_index_bytes),
            "total_arena_bytes": int(st.total_arena_bytes),
            "queries": int(st.queries),
            "avg_query_us": round(avg_us, 2),
            "last_query_us": round(float(st.last_query_ns) / 1000.0, 2),
            "gate_open_count": int(st.gate_open_count),
            "gate_close_count": int(st.gate_close_count),
            "helpful_count": int(st.helpful_count),
            "harmful_count": int(st.harmful_count),
            "neutral_count": int(st.neutral_count),
            "writes_count": int(st.writes_count),
            "dedup_hits": int(st.dedup_hits),
            "vetoes_count": int(st.vetoes_count),
            "last_gate_vote": int(st.last_gate_vote),
            "last_beta": round(float(st.last_beta_q4) / 16.0, 3),
            "lsh_index_bytes": int(st.lsh_index_bytes),
            "last_candidates_scanned": int(st.last_candidates_scanned),
            "lsh_active": bool(st.lsh_active),
            "lsh_threshold": int(st.lsh_threshold),
        }

    def set_lsh(self, threshold: int) -> None:
        self.lib.adaptor_set_lsh(self.ptr, int(max(0, threshold)))

    def save(self, path: str | Path) -> bool:
        return self.lib.adaptor_save(self.ptr, str(path).encode("utf-8")) == 0

    def load(self, path: str | Path) -> bool:
        return self.lib.adaptor_load(self.ptr, str(path).encode("utf-8")) == 0

    def close(self) -> None:
        if getattr(self, "ptr", None):
            self.lib.adaptor_destroy(self.ptr)
            self.ptr = None

    def __del__(self) -> None:
        self.close()
