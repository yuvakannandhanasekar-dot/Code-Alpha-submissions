"""Create sample test images in samples/ (dark ink on paper, like real scans):
characters, digits, words and a multi-line paragraph.

Uses handwriting-style system fonts when available (Ink Free, Segoe Print,
Lucida Handwriting...) so the samples are *not* from the training data, plus
one image composed from EMNIST test-set glyphs (unseen writers)."""

import os
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "samples")
FONT_DIRS = [r"C:\Windows\Fonts", "/usr/share/fonts", "/Library/Fonts", "/System/Library/Fonts"]
# Ink Free is held out of CRNN training (see hwr/data.py), so samples are unseen.
FONT_NAMES = ["Inkfree.ttf"]


def find_fonts():
    found = []
    for d in FONT_DIRS:
        for n in FONT_NAMES:
            p = os.path.join(d, n)
            if os.path.exists(p):
                found.append(p)
    return found


def paper(img: Image.Image, rng: random.Random, photo: bool) -> np.ndarray:
    a = np.array(img).astype(np.float32)
    if photo:  # simulate a phone photo: tinted paper, shading, noise, tilt
        h, w = a.shape
        grad = np.linspace(rng.uniform(0.75, 0.9), 1.0, w)[None, :]
        a = a * grad * rng.uniform(0.85, 0.95) + np.random.normal(0, 6, a.shape)
        m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-4, 4), 1.0)
        a = cv2.warpAffine(a, m, (w, h), borderValue=float(np.median(a)))
        a = cv2.GaussianBlur(a, (3, 3), 0.8)
    return np.clip(a, 0, 255).astype(np.uint8)


def render(text, font_path, size, rng, photo=False):
    font = ImageFont.truetype(font_path, size)
    lines = text.split("\n")
    dummy = ImageDraw.Draw(Image.new("L", (1, 1)))
    bbs = [dummy.textbbox((0, 0), ln, font=font) for ln in lines]
    w = max(b[2] for b in bbs) + size
    lh = int(size * 1.6)
    img = Image.new("L", (w, lh * len(lines) + size), 255)
    d = ImageDraw.Draw(img)
    for i, ln in enumerate(lines):
        d.text((size // 2, size // 2 + i * lh), ln, font=font, fill=rng.randint(0, 60))
    return paper(img, rng, photo)


def save(name, arr):
    os.makedirs(OUT, exist_ok=True)
    cv2.imwrite(os.path.join(OUT, name), arr)
    print("wrote", os.path.join("samples", name))


def main():
    rng = random.Random(7)
    fonts = find_fonts()
    if fonts:
        f0 = fonts[0]
        save("char_A.png", render("A", f0, 160, rng))
        save("char_g.png", render("g", f0, 160, rng))
        save("digit_7.png", render("7", f0, 160, rng))
        save("digits_2025.png", render("2 0 2 5", f0, 90, rng))
        save("word_hello.png", render("Hello", f0, 80, rng))
        save("sentence.png", render("The quick brown fox", f0, 64, rng))
        save("paragraph_photo.png",
             render("Deep learning reads\nhandwritten text\nin 2025", f0, 60, rng, photo=True))

    # One sample built from EMNIST *test* glyphs (writers never seen in training).
    try:
        from hwr.data import build_glyph_bank, render_line
        bank = build_glyph_bank(train=False, per_class=300)
        lines = [render_line(t, bank, rng) for t in ["Handwriting model", "works on 47 words"]]
        w = max(l.shape[1] for l in lines)
        page = np.vstack([np.pad(l, ((8, 8), (8, 8 + w - l.shape[1]))) for l in lines])
        page = cv2.resize(255 - page, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        save("emnist_lines.png", page)
    except Exception as ex:  # dataset not downloaded yet
        print("skipped EMNIST sample:", ex)


if __name__ == "__main__":
    main()
