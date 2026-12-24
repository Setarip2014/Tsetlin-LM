#!/usr/bin/env python3
"""
build_assoc_bank.py — Build 100% pure-integer 256-bit POPCNT Associative Memory
bank (data/assoc_bank_v14.bin) matching alien-chat/assoc_mem.h bit-for-bit.

Sources:
  1. data/assoc_seed_v14.jsonl (8,658 zero-leakage clean conversational Q&A pairs
     from the v14a training corpus)
  2. ~65 concise verified general-knowledge + Alien-TM identity facts
     (checked for zero overlap against held-out val_chat / val_chat_clean)
"""
import json
import os
import re
import struct
import time
import numpy as np
import sentencepiece as spm

ROOT = os.path.dirname(os.path.abspath(__file__))
SEED_PATH = os.path.join(ROOT, "data", "assoc_seed_v14.jsonl")
CODEC_PATH = os.path.join(ROOT, "data", "bpe8192_codec.bin")
SPM_PATH = os.path.join(ROOT, "data", "spm_chat8192.model")
RANK_PATH = os.path.join(ROOT, "data", "tok_rank_chat8192.u16")
VAL_CHAT = os.path.join(ROOT, "data", "val_chat.u16")
VAL_CLEAN = os.path.join(ROOT, "data", "val_chat_clean.u16")
OUT_PATH = os.path.join(ROOT, "data", "assoc_bank_v14.bin")

ASSOC_BANK_MAGIC = 0x41534F43
ASSOC_BANK_VER = 2
ASSOC_KW_MAX = 12
ASSOC_VAL_MAX = 64
ENTRY_SIZE = 224  # 32 + 48 + 12 + 1 + 1 + 2 + 128

STOPS = {
    "the", "an", "is", "are", "am", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "for", "with", "by", "from", "into",
    "and", "or", "but", "not", "so", "if", "then", "than", "as",
    "it", "its", "this", "that", "these", "those",
    "me", "my", "you", "your", "we", "our", "us", "they", "them", "their",
    "he", "him", "his", "she", "her",
    "do", "does", "did", "can", "could", "would", "should", "will", "may", "might",
    "have", "has", "had", "get", "got", "make", "some", "any", "very", "just",
    "really", "please", "tell", "about", "there", "here", "all", "also", "like",
    "more", "most", "much", "many", "such", "one", "two", "give", "know", "want",
    "need", "think", "going", "looking", "trying", "wondering", "learning", "school",
}
QWORDS = {"who", "what", "how", "why", "where", "when", "hi", "hello", "hey", "howdy"}

# Curated concise factual + Alien-TM identity exemplars (general reference facts)
CURATED_QA = [
    # Alien-TM Identity & Architecture
    ("Who are you?", "I am Alien-TM, a 100% pure-integer Tsetlin Machine language model running with zero floating-point math and zero backpropagation."),
    ("What is your name?", "My name is Alien-TM. I run entirely on integer Tsetlin Machine clauses, a bit-packed POPCNT associative memory, and a Boolean Blackboard reasoner."),
    ("How do you work?", "I use routed integer Tsetlin clauses, a bit-packed 256-bit POPCNT associative memory, and a Boolean Blackboard reasoner—zero floating-point math, zero matrix multiplies, and zero backprop."),
    ("What is a Tsetlin Machine?", "A Tsetlin Machine is a discrete learning algorithm that builds propositional logic clauses (AND/NOT rules) using integer automata counters and local stochastic feedback instead of gradient descent."),
    ("How does /learn work?", "Use /learn followed by a fact or 'question => answer'. It hashes your content words into my 256-bit POPCNT associative memory so I can recall it immediately on the next turn."),
    ("Can you run without a GPU?", "Yes! I run on a single CPU core using pure integer bitwise operations, with zero GPU, zero floating-point instructions, and zero backpropagation."),
    ("Why are you called Alien-TM?", "Because unlike Transformers that rotate continuous vectors through neural layers, I reason with discrete Boolean clauses, POPCNT associative retrieval, and microsecond rollout search."),
    ("What makes you different from a Transformer?", "A Transformer uses floating-point matrix multiplications and backpropagation. I use pure-integer Tsetlin logic clauses, local stochastic updates, bit-packed POPCNT memory, and a discrete Boolean Blackboard."),
    # Everyday Science & Nature
    ("Explain why the sky looks blue during the day.", "Sunlight contains all colors, and molecules in Earth's atmosphere scatter shorter blue wavelengths much more strongly than red ones—a process called Rayleigh scattering—making the daytime sky look blue."),
    ("Why is the sky blue?", "Earth's atmosphere scatters shorter blue wavelengths of sunlight much more strongly than longer red wavelengths, a phenomenon called Rayleigh scattering."),
    ("Why are sunsets red and orange?", "At sunset, sunlight travels through a thicker layer of atmosphere, scattering away most of the blue light and leaving longer red and orange wavelengths to reach your eyes."),
    ("What causes rain?", "Rain forms when water evaporates into vapor, rises and cools in the atmosphere to condense around tiny particles into cloud droplets, and grows heavy enough to fall back to Earth."),
    ("What is photosynthesis?", "Photosynthesis is the process plants, algae, and some bacteria use to convert sunlight, water, and carbon dioxide into glucose for energy while releasing oxygen."),
    ("What is gravity?", "Gravity is the fundamental force of attraction between objects with mass. It keeps planets in orbit around the Sun and holds us on Earth's surface."),
    ("Why do we have seasons?", "Earth has seasons because its axis is tilted by about 23.5 degrees as it orbits the Sun, causing each hemisphere to receive more direct sunlight in summer and less in winter."),
    ("What causes thunder and lightning?", "Lightning is a giant electrical discharge caused by charge buildup inside storm clouds. It superheats the surrounding air so rapidly that the air expands explosively, creating the sound wave we hear as thunder."),
    ("What is the boiling point of water?", "At standard sea-level atmospheric pressure, pure water boils at 100 degrees Celsius (212 degrees Fahrenheit) and freezes at 0 degrees Celsius (32 degrees Fahrenheit)."),
    ("What is the speed of light?", "Light travels through a vacuum at approximately 299,792 kilometers per second, or about 186,282 miles per second."),
    ("How far is the Earth from the Sun?", "Earth orbits the Sun at an average distance of about 150 million kilometers (93 million miles), which sunlight takes roughly 8 minutes and 20 seconds to cross."),
    ("Why does the Moon have phases?", "The Moon's phases happen because as it orbits Earth every 29.5 days, we see changing fractions of its sunlit half from our viewpoint."),
    ("What causes ocean tides?", "Ocean tides are caused mainly by the gravitational pull of the Moon—and to a smaller extent the Sun—combined with Earth's rotation."),
    ("What is the largest planet in our solar system?", "Jupiter is the largest planet in our solar system—a gas giant more than eleven times wider than Earth."),
    ("How many planets are in our solar system?", "There are eight planets in our solar system: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, and Neptune."),
    ("What is DNA?", "DNA (deoxyribonucleic acid) is the double-helix molecule that carries genetic instructions for the growth, development, functioning, and reproduction of living organisms."),
    ("How does the human heart work?", "The human heart is a four-chambered muscular pump that sends oxygen-poor blood to the lungs to pick up oxygen, then pumps oxygen-rich blood throughout the body."),
    ("Why do we sleep?", "Sleep lets the brain consolidate memories, clear metabolic waste, and repair tissues while restoring energy for the immune and nervous systems."),
    ("Why is ice less dense than liquid water?", "When water freezes, hydrogen bonds lock molecules into an open hexagonal crystal lattice with more empty space than liquid water, making ice float."),
    ("What is electricity?", "Electricity is the movement or buildup of electric charge, usually electrons flowing through a conductor like copper wire to deliver energy."),
    ("How do magnets work?", "Magnets produce a magnetic field from the aligned spins of electrons inside magnetic materials, causing opposite poles to attract and like poles to repel."),
    ("What is sound?", "Sound is a mechanical vibration that travels as pressure waves through air, water, or solid materials until it reaches our ears."),
    ("Why do leaves change color in autumn?", "In autumn, shorter days and cooler weather cause trees to stop producing green chlorophyll, revealing yellow, orange, and red pigments underneath."),
    ("What is an atom?", "An atom is the basic building block of matter, made of a dense nucleus of protons and neutrons surrounded by a cloud of negatively charged electrons."),
    ("What is the greenhouse effect?", "The greenhouse effect occurs when gases like carbon dioxide, methane, and water vapor trap outgoing infrared heat in Earth's atmosphere, keeping the planet warm."),
    ("What causes earthquakes?", "Earthquakes happen when stress builds up along tectonic plate boundaries or faults in Earth's crust and suddenly releases as seismic waves."),
    ("What is a black hole?", "A black hole is a region of spacetime where gravity is so strong that nothing—not even light—can escape once it crosses the event horizon."),
    ("How do airplanes fly?", "Airplanes fly by using engines for forward thrust and curved wings that deflect air downward, generating upward lift greater than the plane's weight."),
    ("What is evaporation?", "Evaporation is the process where liquid molecules at the surface gain enough heat energy to escape into the air as a gas or vapor."),
    ("What is friction?", "Friction is the resistive force that opposes motion when two surfaces slide or rub against each other, converting kinetic energy into heat."),
    # Geography, Computing & Everyday Knowledge
    ("What is the capital of France?", "The capital of France is Paris, famous for the Eiffel Tower, the Louvre, and the Seine River."),
    ("What is the capital of Japan?", "The capital of Japan is Tokyo, one of the largest and most populous metropolitan areas in the world."),
    ("What is the largest ocean on Earth?", "The Pacific Ocean is the largest and deepest ocean on Earth, covering roughly one-third of the planet's surface."),
    ("What is the tallest mountain on Earth?", "Mount Everest, in the Himalayas on the border of Nepal and Tibet, is Earth's highest mountain above sea level at 8,849 meters (29,032 feet)."),
    ("How many continents are there?", "There are seven continents on Earth: Africa, Antarctica, Asia, Australia, Europe, North America, and South America."),
    ("What is a CPU?", "A CPU (Central Processing Unit) is the primary processor in a computer that fetches, decodes, and executes instructions to run programs."),
    ("What is RAM?", "RAM (Random Access Memory) is fast, temporary working memory that stores active programs and data while a computer is running."),
    ("What is binary?", "Binary is a base-2 number system using only two digits, 0 and 1, which maps directly to off and on electrical states in digital computers."),
    ("What is open source software?", "Open source software is code published under a license that lets anyone inspect, modify, improve, and redistribute it."),
    ("What is a compiler?", "A compiler is a program that translates human-readable source code, like C or Rust, into machine instructions that a CPU can execute directly."),
    ("What is the internet?", "The internet is a global network of interconnected computers and routers that exchange data packets using standardized protocols like TCP/IP."),
    ("What is encryption?", "Encryption scrambles readable data into ciphertext using a secret key so only authorized parties with the right key can decode it."),
    ("How can I improve my focus?", "Try working in short distraction-free blocks like 25 minutes on and 5 minutes off, silence notifications, and pick one clear task at a time."),
    ("How can I sleep better at night?", "Keep a consistent bedtime, dim screens an hour before bed, avoid caffeine late in the day, and keep your bedroom cool and dark."),
    ("What are some healthy breakfast ideas?", "Great healthy breakfasts include oatmeal with berries and nuts, Greek yogurt with fruit, scrambled eggs with spinach, or whole-grain toast with avocado."),
    ("How do I brew a good cup of coffee?", "Use freshly ground beans, clean water just off the boil (about 93 C / 200 F), and a ratio near 1 gram of coffee per 16 grams of water."),
    ("Can you tell me a quick joke?", "Why do programmers prefer dark mode? Because light attracts bugs!"),
    ("Tell me a fun fact.", "Octopuses have three hearts, blue copper-based blood, and nine brains—one central brain plus a smaller nervous cluster in each arm."),
]


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def fnv1a_32(b: bytes) -> int:
    h = 2166136261
    for c in b:
        h ^= c
        h = (h * 16777619) & 0xFFFFFFFF
    return h if h != 0 else 1


def norm_word(w: str) -> str:
    n = len(w)
    if n >= 5 and w.endswith("es") and w[-3] in ("h", "x", "s", "z"):
        return w[:-2]
    if n >= 4 and w.endswith("s") and w[-2] not in ("s", "u", "i"):
        return w[:-1]
    return w


def load_codec_lookup(codec_path: str):
    with open(codec_path, "rb") as f:
        hdr = struct.unpack("<10I", f.read(40))
        magic, V, bos, eos, uid, tid, aid, eid, byte_base, pool_bytes = hdr
        assert magic == 0x42504538
        f.seek(40 + V * 4)  # skip score_q
        piece_off = struct.unpack(f"<{V}I", f.read(V * 4))
        piece_len = struct.unpack(f"<{V}H", f.read(V * 2))
        piece_type = f.read(V)
        pool = f.read(pool_bytes)
    lut = {}
    for i in range(V):
        if piece_type[i] != 0:
            continue
        p = pool[piece_off[i] : piece_off[i] + piece_len[i]]
        if p not in lut:
            lut[p] = i
    return V, aid, lut


def word_idf_wt(lut: dict, tok_rank: np.ndarray, V: int, w: str, is_qw: bool) -> int:
    if is_qw:
        return 4
    nw = norm_word(w)[:31]
    wb = nw.encode("ascii")
    sp_pref = b"\xe2\x96\x81"
    for cand in (sp_pref + wb, sp_pref + wb[:1].upper() + wb[1:], wb):
        tid = lut.get(cand, -1)
        if 0 <= tid < V:
            return min(60, 6 + (int(tok_rank[tid]) >> 7))
    return 64


def extract_key(lut: dict, tok_rank: np.ndarray, V: int, text: str):
    words = re.findall(r"[A-Za-z0-9]+", text.lower())
    all_wid = []
    all_wt = []
    seen = set()
    for w in words:
        if len(w) <= 1 or w in STOPS:
            continue
        is_qw = w in QWORDS
        nw = norm_word(w)[:31]
        wid = fnv1a_32(nw.encode("ascii"))
        if wid in seen:
            continue
        seen.add(wid)
        all_wid.append(wid)
        all_wt.append(word_idf_wt(lut, tok_rank, V, w, is_qw))
        if len(all_wid) >= 64:
            break

    order = sorted(range(len(all_wid)), key=lambda i: (-all_wt[i], i))[:ASSOC_KW_MAX]
    kw = [all_wid[i] for i in order]
    wt = [all_wt[i] for i in order]
    hv = [0, 0, 0, 0]
    for wid in kw:
        h = splitmix64((wid * 0x9E3779B97F4A7C15 + 0xA5A5A5A55A5A5A5A) & 0xFFFFFFFFFFFFFFFF)
        for b in range(4):
            bit = (h >> (b * 16)) & 255
            hv[bit >> 6] |= 1 << (bit & 63)
    return hv, kw, wt


def encode_asst_reply(sp: spm.SentencePieceProcessor, asst_id: int, text: str):
    ids = sp.encode(f"<|assistant|>{text.strip()}", out_type=int)
    start = 0
    for i, t in enumerate(ids):
        if t == asst_id:
            start = i + 1
            break
    toks = [t for t in ids[start:] if t >= 7][:ASSOC_VAL_MAX]
    return toks


def main():
    t0 = time.time()
    V, asst_id, lut = load_codec_lookup(CODEC_PATH)
    tok_rank = np.fromfile(RANK_PATH, dtype=np.uint16)
    sp = spm.SentencePieceProcessor(model_file=SPM_PATH)

    val_norm_snippets = set()
    for vp in (VAL_CHAT, VAL_CLEAN):
        if os.path.exists(vp):
            vids = np.fromfile(vp, dtype=np.uint16).tolist()
            vtxt = sp.decode(vids)
            for seg in vtxt.split("<|user|>"):
                seg = seg.split("<|assistant|>")[0].strip().lower()
                if len(seg) >= 24:
                    val_norm_snippets.add(re.sub(r"\s+", " ", seg)[:80])

    rows = []
    seen_q = set()
    skipped_val = 0

    for q, a in CURATED_QA:
        qn = re.sub(r"\s+", " ", q.strip().lower())[:80]
        if qn in seen_q:
            continue
        if qn in val_norm_snippets:
            skipped_val += 1
            continue
        seen_q.add(qn)
        rows.append((q.strip(), a.strip(), "curated"))

    if os.path.exists(SEED_PATH):
        with open(SEED_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                q = obj.get("q", "").strip()
                a = obj.get("a", "").strip()
                if len(q) < 6 or len(a) < 12:
                    continue
                qn = re.sub(r"\s+", " ", q.lower())[:80]
                if qn in seen_q:
                    continue
                if qn in val_norm_snippets:
                    skipped_val += 1
                    continue
                seen_q.add(qn)
                rows.append((q, a, obj.get("src", "seed")))

    entries = []
    for q, a, src in rows:
        hv, kw, wt = extract_key(lut, tok_rank, V, q)
        if len(kw) < 2 and src != "curated":
            continue
        if len(kw) == 0:
            continue
        vtoks = encode_asst_reply(sp, asst_id, a)
        if len(vtoks) < 4:
            continue
        kw_pad = kw + [0] * (ASSOC_KW_MAX - len(kw))
        wt_pad = wt + [0] * (ASSOC_KW_MAX - len(wt))
        vt_pad = vtoks + [0] * (ASSOC_VAL_MAX - len(vtoks))
        rec = struct.pack(
            f"<4Q{ASSOC_KW_MAX}I{ASSOC_KW_MAX}BBBH{ASSOC_VAL_MAX}H",
            hv[0], hv[1], hv[2], hv[3],
            *kw_pad,
            *wt_pad,
            len(kw),
            0,  # is_learned = 0
            len(vtoks),
            *vt_pad,
        )
        assert len(rec) == ENTRY_SIZE
        entries.append(rec)

    with open(OUT_PATH, "wb") as f:
        f.write(struct.pack("<4I", ASSOC_BANK_MAGIC, ASSOC_BANK_VER, len(entries), ENTRY_SIZE))
        for rec in entries:
            f.write(rec)

    sz = os.path.getsize(OUT_PATH)
    print(f"Built {OUT_PATH}: {len(entries)} entries ({len(CURATED_QA)} curated + {len(entries) - len(CURATED_QA)} seed), "
          f"skipped_val_leak={skipped_val}, size={sz:,} B ({sz / (1024*1024):.2f} MiB) in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
