"""Benchmark the recognisers on handwriting never used for training.

  * Ink Free font sentences (held out from CRNN training): clean scan,
    phone-photo style, and thick "mouse pen" style like the app canvas.
  * Lines composed from EMNIST *test* glyphs (unseen writers).

    python evaluate.py                # CRNN with and without the dictionary
    python evaluate.py --show 10      # also print some predictions
"""

import argparse
import os
import random
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hwr.recognizer import HandwritingRecognizer

SENTENCES = [
    "The quick brown fox jumps", "Deep learning reads text", "handwritten notes are easy",
    "Meet me at the station", "Please call me tomorrow", "My phone number is 5550142",
    "We bought 12 apples today", "The weather is nice", "Machine vision model",
    "Happy birthday Sarah", "Send the report by Friday", "I love reading books",
    "Water the garden plants", "Open the window please", "Room 204 second floor",
    "Good morning everyone", "Thank you very much", "The meeting starts at 9",
    "Write your name here", "Learning never stops", "Coffee and cake", "See you in March",
    "Neural networks learn", "Return the library book", "Buy milk eggs and bread",
    "This is my final answer", "Keep calm and code", "Welcome to the city",
    "Hello world", "Recognition works well",
]


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def font_image(text, style, rng):
    path = r"C:\Windows\Fonts\Inkfree.ttf"
    if not os.path.exists(path):
        return None
    size = rng.randint(44, 80)
    font = ImageFont.truetype(path, size)
    x0, y0, x1, y1 = font.getbbox(text)
    img = Image.new("L", (x1 + 60, y1 + 60), 255)
    d = ImageDraw.Draw(img)
    if style == "pen":  # uniform thick strokes, like drawing with a mouse
        d.text((30, 30), text, font=font, fill=0, stroke_width=max(1, size // 22), stroke_fill=0)
    else:
        d.text((30, 30), text, font=font, fill=rng.randint(0, 60))
    a = np.asarray(img, np.float32)
    if style == "photo":
        h, w = a.shape
        a = a * np.linspace(0.75, 1.0, w)[None] * 0.9 + np.random.normal(0, 6, a.shape)
        m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-4, 4), 1.0)
        a = cv2.warpAffine(a, m, (w, h), borderValue=float(np.median(a)))
    return np.clip(a, 0, 255).astype(np.uint8)


def build_benchmark(seed=0):
    rng = random.Random(seed)
    np.random.seed(seed)
    items = []
    for style in ("clean", "photo", "pen"):
        for s in SENTENCES:
            img = font_image(s, style, rng)
            if img is not None:
                items.append((f"inkfree-{style}", s, img))
    from hwr.data import build_glyph_bank, render_line
    bank = build_glyph_bank(train=False, per_class=300)
    for s in SENTENCES:
        line = render_line(s, bank, rng)
        img = 255 - cv2.resize(np.pad(line, 10), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        items.append(("emnist-test-writers", s, img))
    return items


def score(r, items, use_lexicon, show=0):
    stats = {}
    shown = 0
    t0 = time.time()
    for group, gt, img in items:
        pred = r.recognize_text(img, use_lexicon=use_lexicon).replace("\n", " ")
        g = stats.setdefault(group, [0, 0, 0, 0, 0])
        g[0] += edit_distance(pred, gt)
        g[1] += len(gt)
        gw, pw = gt.split(), pred.split()
        g[2] += sum(a == b for a, b in zip(gw, pw)) if len(gw) == len(pw) else \
            sum(w in pw for w in gw)
        g[3] += len(gw)
        g[4] += pred == gt
        if shown < show and pred != gt:
            print(f"   [{group}] gt: {gt!r:32s} pred: {pred!r}")
            shown += 1
    per_img = (time.time() - t0) / len(items) * 1000
    return stats, per_img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crnn-model")
    ap.add_argument("--show", type=int, default=0)
    args = ap.parse_args()
    r = HandwritingRecognizer(crnn_model=args.crnn_model)
    items = build_benchmark()
    for lex in (False, True):
        if lex and r.lexicon is None:
            continue
        stats, ms = score(r, items, lex, args.show)
        print(f"\nCRNN {'+ dictionary' if lex else '(greedy)'}   ({ms:.0f} ms / image)")
        print(f"  {'set':22s} {'CER':>7s} {'word acc':>9s} {'line acc':>9s}")
        tot = np.zeros(5)
        for g, v in stats.items():
            tot += v
            n = sum(1 for it in items if it[0] == g)
            print(f"  {g:22s} {v[0] / v[1] * 100:6.2f}% {v[2] / v[3] * 100:8.1f}% {v[4] / n * 100:8.1f}%")
        print(f"  {'ALL':22s} {tot[0] / tot[1] * 100:6.2f}% {tot[2] / tot[3] * 100:8.1f}% "
              f"{tot[4] / len(items) * 100:8.1f}%")


if __name__ == "__main__":
    main()
