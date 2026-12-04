"""Dictionary-aware CTC decoding.

Greedy CTC decoding picks the best character per frame, so one bad frame
gives "guick" for "quick".  Here every decoded word is compared with similar
English words (edit distance <= 2, found with a SymSpell-style deletion
index) and each candidate is rescored with the CRNN's own CTC likelihood
over that word's frames plus a word-frequency prior:

    score(w) = log P_ctc(w | frames) + lm_weight * log P(w)

The original reading is kept unless a dictionary word explains the image
about as well and is a real word, so numbers, names and rare words survive.
"""

from __future__ import annotations

import math
import os
from functools import lru_cache

import torch
import torch.nn.functional as F

WORDS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "words_en.tsv")


def _deletes(word: str, depth: int) -> set[str]:
    out, frontier = {word}, {word}
    for _ in range(depth):
        frontier = {w[:i] + w[i + 1:] for w in frontier for i in range(len(w))} - out
        out |= frontier
    return out


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


class Lexicon:
    def __init__(self, path: str = WORDS_FILE, max_words: int = 30000,
                 lm_weight: float = 0.3, oov_logprob: float = -24.0):
        self.logp: dict[str, float] = {}
        counts = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                w, c = line.split("\t")
                counts.append((w, int(c)))
                if len(counts) >= max_words:
                    break
        total = sum(c for _, c in counts)
        self.logp = {w: math.log(c / total) for w, c in counts}
        self.lm_weight, self.oov_logprob = lm_weight, oov_logprob
        self.index: dict[str, list[str]] = {}
        for w in self.logp:
            for d in _deletes(w, self._depth(w)):
                self.index.setdefault(d, []).append(w)

    @staticmethod
    def _depth(w: str) -> int:
        return 1 if len(w) <= 4 else 2

    def __contains__(self, w: str) -> bool:
        return w.lower() in self.logp

    @lru_cache(maxsize=4096)
    def candidates(self, word: str) -> tuple[str, ...]:
        w = word.lower()
        depth = self._depth(w)
        found = set()
        for d in _deletes(w, depth):
            for c in self.index.get(d, ()):
                if c not in found and edit_distance(w, c) <= self._depth(c):
                    found.add(c)
        # Most frequent first; cap to keep scoring fast.
        return tuple(sorted(found, key=lambda c: -self.logp[c])[:60])


def _case_like(cand: str, raw: str) -> list[str]:
    """Case variants worth scoring (the CTC score decides between them)."""
    variants = {cand, cand.capitalize()}
    if sum(c.isupper() for c in raw) >= max(2, len(raw) // 2):
        variants.add(cand.upper())
    if cand == "i":
        variants.add("I")
    return list(variants)


def _encode(text: str, alphabet: str) -> list[int]:
    return [alphabet.index(c) + 1 for c in text]


def ctc_word_scores(log_probs: torch.Tensor, words: list[str], alphabet: str) -> torch.Tensor:
    """log P(word | frames) for each word, frames = log_probs (T, C)."""
    T = log_probs.shape[0]
    targets = [_encode(w, alphabet) for w in words]
    lp = log_probs[:, None, :].expand(T, len(words), log_probs.shape[-1])
    flat = torch.tensor([t for ts in targets for t in ts], dtype=torch.long)
    nll = F.ctc_loss(lp, flat, torch.full((len(words),), T, dtype=torch.long),
                     torch.tensor([len(t) for t in targets]), blank=0,
                     reduction="none", zero_infinity=True)
    nll[nll == 0] = float("inf")  # zero_infinity maps impossible paths to 0
    return -nll


def greedy_with_frames(log_probs: torch.Tensor, alphabet: str):
    """Greedy CTC decode keeping (char, first_frame, last_frame, confidence)."""
    conf, idx = log_probs.exp().max(-1)
    chars, prev = [], 0
    for t, k in enumerate(idx.tolist()):
        if k != 0 and k == prev and chars:
            c = chars[-1]
            chars[-1] = (c[0], c[1], t, max(c[3], float(conf[t])))
        elif k != 0:
            chars.append((alphabet[k - 1], t, t, float(conf[t])))
        prev = k
    return chars


def _best_word(span_lp: torch.Tensor, raw: str, alphabet: str, lexicon: Lexicon,
               max_alternatives: int):
    """Best reading of one word's frames: (text, score, alternatives)."""
    cands = []
    for c in lexicon.candidates(raw):
        cands += _case_like(c, raw)
    cands = list(dict.fromkeys([raw] + cands))
    ctc = ctc_word_scores(span_lp, cands, alphabet)
    prior = torch.tensor([lexicon.logp.get(c.lower(), lexicon.oov_logprob) for c in cands])
    total = ctc + lexicon.lm_weight * prior
    order = total.argsort(descending=True).tolist()
    top = order[:max_alternatives]
    probs = torch.softmax(total[top], 0).tolist()
    return cands[order[0]], float(total[order[0]]), [(cands[i], round(p, 3)) for i, p in zip(top, probs)]


def decode_line(logits: torch.Tensor, alphabet: str, lexicon: Lexicon | None,
                max_alternatives: int = 4, space_weight: float = 1.0) -> dict:
    """Decode one line's logits (T, C) into text plus per-word details:
    {"text", "confidence", "words": [{"text", "raw", "confidence", "corrected",
     "chars": [(c, conf)], "alternatives": [(word, prob)]}]}

    With a lexicon, neighbouring pieces may be joined into one word when the
    network's space evidence is weak and a dictionary word explains them
    better ("to morrow" -> "tomorrow")."""
    log_probs = logits.log_softmax(-1)
    T = log_probs.shape[0]
    chars = greedy_with_frames(log_probs, alphabet)

    # Group characters into words at space characters.
    groups, cur = [], []
    for ch in chars:
        if ch[0] == " ":
            if cur:
                groups.append(cur)
            cur = []
        else:
            cur.append(ch)
    if cur:
        groups.append(cur)
    if not groups:
        return {"text": "", "confidence": 0.0, "words": []}

    n = len(groups)
    raws = ["".join(c[0] for c in g) for g in groups]
    # Frame spans: halfway to the neighbouring words.
    cuts = [0] + [(groups[i][-1][2] + groups[i + 1][0][1]) // 2 + 1 for i in range(n - 1)] + [T]

    def word_info(gs, text, alts=(), corrected=False, conf=None):
        cs = [c for g in gs for c in g]
        return {"text": text, "raw": "".join(c[0] for c in cs),
                "confidence": round(conf if conf is not None else sum(c[3] for c in cs) / len(cs), 3),
                "chars": [(c[0], round(c[3], 3)) for c in cs],
                "alternatives": list(alts), "corrected": corrected}

    if lexicon is None:
        words = [word_info([g], r) for g, r in zip(groups, raws)]
    else:
        space = alphabet.index(" ") + 1
        wlp = log_probs.clone()  # words never contain spaces: fold space into blank
        wlp[:, 0] = torch.logaddexp(log_probs[:, 0], log_probs[:, space])
        wlp[:, space] = -1e4
        p_space = log_probs[:, space].exp()
        gap_space = [float(p_space[groups[i][-1][2]:groups[i + 1][0][1] + 1].max())
                     for i in range(n - 1)]

        def correctable(r):
            return r.isalpha() and (len(r) >= 2 or r in "iaIA")

        seg_cache = {}

        def segment(i, j):  # groups i..j-1 read as one word
            if (i, j) not in seg_cache:
                raw = "".join(raws[i:j])
                lp = wlp[cuts[i]:cuts[j]]
                if all(correctable(r) for r in raws[i:j]):
                    seg_cache[i, j] = _best_word(lp, raw, alphabet, lexicon, max_alternatives)
                else:
                    seg_cache[i, j] = (raw, float(ctc_word_scores(lp, [raw], alphabet)[0]), [])
            return seg_cache[i, j]

        eps = 1e-4
        best = [0.0] + [-math.inf] * n
        back = [0] * (n + 1)
        for j in range(1, n + 1):
            for k in range(1, 4):
                i = j - k
                if i < 0:
                    break
                if k > 1 and not all(correctable(r) for r in raws[i:j]):
                    continue
                sc = best[i] + segment(i, j)[1]
                sc += space_weight * sum(math.log(1 - gap_space[m] + eps) for m in range(i, j - 1))
                if i > 0:
                    sc += space_weight * math.log(gap_space[i - 1] + eps)
                if sc > best[j]:
                    best[j], back[j] = sc, i
        segs, j = [], n
        while j > 0:
            segs.append((back[j], j))
            j = back[j]
        words = []
        for i, j in reversed(segs):
            text, _, alts = segment(i, j)
            raw = "".join(raws[i:j])
            changed = text != raw or j - i > 1
            conf = alts[0][1] if (changed and alts) else None
            words.append(word_info(groups[i:j], text, alts, changed, conf))

    text = " ".join(w["text"] for w in words)
    conf = sum(w["confidence"] for w in words) / len(words) if words else 0.0
    return {"text": text, "confidence": conf, "words": words}
