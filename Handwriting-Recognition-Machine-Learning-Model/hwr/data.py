"""Datasets: MNIST / EMNIST characters, synthetic handwritten text lines built
from EMNIST glyphs, and an optional loader for real line datasets (e.g. IAM)."""

from __future__ import annotations

import math
import os
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .charsets import ASCENDERS, CHARSETS, CRNN_ALPHABET, DESCENDERS
from .preprocess import LINE_HEIGHT, load_gray, normalize_line, to_ink

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


# --------------------------------------------------------------------------
# Character datasets
# --------------------------------------------------------------------------
def load_char_dataset(name: str, train: bool, root: str = DATA_DIR):
    """Return (images uint8 tensor (N,28,28) upright, labels long tensor, classes)."""
    from torchvision import datasets

    if name == "mnist":
        ds = datasets.MNIST(root, train=train, download=True)
        x, y = ds.data, ds.targets
    elif name.startswith("emnist-"):
        split = name.split("-", 1)[1]
        ds = datasets.EMNIST(root, split=split, train=train, download=True)
        x = ds.data.transpose(1, 2).contiguous()  # EMNIST is stored transposed
        y = ds.targets
        if split == "letters":
            y = y - 1
    else:
        raise ValueError(f"Unknown dataset {name}; choose from {list(CHARSETS)}")
    return x, y.long(), CHARSETS[name]


def augment_batch(x: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
    """Random affine (rotate / scale / shear / shift) + stroke thickness jitter,
    applied to a whole (B,1,28,28) batch at once."""
    b = x.shape[0]
    ang = (torch.rand(b) * 2 - 1) * math.radians(12) * strength
    sc = 1 + (torch.rand(b) * 2 - 1) * 0.12 * strength
    sh = (torch.rand(b) * 2 - 1) * 0.25 * strength
    tx, ty = [(torch.rand(b) * 2 - 1) * 0.12 * strength for _ in range(2)]
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin + sh, tx], 1),
                         torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")
    r = torch.rand(b)
    thick = F.max_pool2d(x, 3, 1, 1)
    thin = -F.max_pool2d(-x, 3, 1, 1)
    x = torch.where((r < 0.15).view(-1, 1, 1, 1), thick, x)
    x = torch.where((r > 0.9).view(-1, 1, 1, 1), thin, x)
    return x


# --------------------------------------------------------------------------
# Glyph bank: EMNIST byclass samples per character, for synthesising lines
# --------------------------------------------------------------------------
def build_glyph_bank(train: bool, per_class: int, root: str = DATA_DIR, seed: int = 0):
    cache = os.path.join(root, f"glyphs_{'train' if train else 'test'}_{per_class}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return {c: z[c if c.isdigit() else ("U" if c.isupper() else "L") + c]
                for c in CHARSETS["emnist-byclass"]}
    x, y, classes = load_char_dataset("emnist-byclass", train, root)
    x, y = x.numpy(), y.numpy()
    rng = np.random.default_rng(seed)
    bank = {}
    for i, c in enumerate(classes):
        idx = np.where(y == i)[0]
        idx = rng.choice(idx, min(per_class, len(idx)), replace=False)
        bank[c] = x[idx]
    # npz keys are case-insensitive on Windows filesystems -> prefix them.
    np.savez_compressed(cache, **{(c if c.isdigit() else ("U" if c.isupper() else "L") + c): v
                                  for c, v in bank.items()})
    return bank


COMMON_WORDS = """the be to of and a in that have it for not on with he as you do at this
but his by from they we say her she or an will my one all would there their what so up out
if about who get which go me when make can like time no just him know take people into year
your good some could them see other than then now look only come its over think also back
after use two how our work first well way even new want because any these give day most us
is was are been has had were said did made find where water long little very still own
hello world deep learning neural network image text read write hand note paper pen letter
number model train test data machine vision recognition character word sentence line page
quick brown fox jumps lazy dog morning evening today tomorrow monday friday city house road
school student teacher book story history science market money price river garden family
friend happy great small large open close start stop green blue red black white yellow
python code computer system digital sample value figure table chapter section result
please thank welcome name address phone email office meeting report project review plan
January March April June July August October December India London Paris York Delhi""".split()


_VOCAB = None


def _vocab():
    """(words, cumulative weights) from the bundled English frequency list,
    with a Zipf-like weighting by rank so common words dominate but rare
    words still appear."""
    global _VOCAB
    if _VOCAB is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "words_en.tsv")
        words = []
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                words = [ln.split("	")[0] for ln in f][:30000]
        words = words or [w.lower() for w in COMMON_WORDS]
        weights = [1.0 / (r + 100) for r in range(len(words))]
        cum, t = [], 0.0
        for w_ in weights:
            t += w_
            cum.append(t)
        _VOCAB = (words, cum)
    return _VOCAB


def random_text(rng: random.Random, max_chars: int = 40) -> str:
    """Sentence-like text: real English words (by frequency), names,
    numbers and some random letter strings (so the model still reads
    characters, not only memorised words)."""
    words_, cum = _vocab()
    out = []
    n_words = rng.choice([1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7])
    for k in range(n_words):
        r = rng.random()
        if r < 0.62:
            w = rng.choices(words_, cum_weights=cum)[0]
        elif r < 0.72:
            w = rng.choice(COMMON_WORDS).lower()
        elif r < 0.84:
            w = str(rng.randint(0, 10 ** rng.randint(1, 6)))
        else:
            n = rng.randint(1, 8)
            pool = rng.choice([CRNN_ALPHABET[36:62], CRNN_ALPHABET[10:36], CRNN_ALPHABET[:62]])
            w = "".join(rng.choice(pool) for _ in range(n))
        c = rng.random()
        if w.isalpha() and w.islower():
            if c < 0.12:
                w = w.upper()
            elif (k == 0 and c < 0.7) or c < 0.2:
                w = w.capitalize()
        out.append(w)
    text = " ".join(out)
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0] if " " in text[:max_chars] else text[:max_chars]
    return text.strip() or "a"


def _crop(g: np.ndarray) -> np.ndarray:
    ys, xs = np.where(g > 30)
    if len(ys) == 0:
        return g
    return g[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]


def render_line(text: str, bank: dict, rng: random.Random) -> np.ndarray:
    """Compose a handwritten-looking line from random EMNIST glyphs.

    EMNIST scales every character to the same size, so lowercase letters are
    re-scaled to a realistic x-height and placed relative to a baseline
    (ascenders full height, descenders dropped below the baseline)."""
    cap = rng.uniform(22, 30)
    x_h = cap * rng.uniform(0.55, 0.68)
    H = int(cap * 2.2)
    base = int(cap * 1.4)
    W = int(len(text) * cap * 1.2 + 40)
    canvas = np.zeros((H, W), np.uint8)
    x = 4
    slant_drift = rng.uniform(-1.5, 1.5)
    for i, ch in enumerate(text):
        if ch == " ":
            x += int(cap * rng.uniform(0.45, 0.85))
            continue
        g = bank[ch][rng.randrange(len(bank[ch]))]
        g = _crop(g)
        gh, gw = g.shape
        if ch.islower() and ch in DESCENDERS:
            th, top = x_h * 1.7, base - x_h
        elif ch.islower() and ch in ASCENDERS:
            th = cap * rng.uniform(0.92, 1.05)
            top = base - th
        elif ch.islower():
            th = x_h * (1.25 if ch in "ij" else 1.0)  # dot of i / j sticks up
            top = base - th
        else:
            th = cap * rng.uniform(0.95, 1.05)
            top = base - th
        th *= rng.uniform(0.92, 1.08)
        nw = max(2, int(round(gw * th / gh * rng.uniform(0.85, 1.15))))
        nh = max(2, int(round(th)))
        g = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_AREA)
        y0 = int(round(top + rng.uniform(-1.5, 1.5) + slant_drift * i / max(1, len(text))))
        y0 = min(max(0, y0), H - nh)
        if x + nw >= W:
            break
        region = canvas[y0:y0 + nh, x:x + nw]
        np.maximum(region, g, out=region)
        x += nw + int(round(rng.uniform(-0.08, 0.18) * cap))
        x = max(x, 1)
    canvas = canvas[:, : x + 4]
    return canvas


def distort_line(img: np.ndarray, rng: random.Random, allow_thin: bool = True) -> np.ndarray:
    """Photometric / geometric augmentation of a white-on-black line image."""
    h, w = img.shape
    # Shear (slanted handwriting) and small rotation.
    shear = rng.uniform(-0.35, 0.35)
    pad = int(abs(shear) * h) + 2
    img = cv2.copyMakeBorder(img, 2, 2, pad, pad, cv2.BORDER_CONSTANT, value=0)
    h, w = img.shape
    m = np.float32([[1, shear, -shear * h / 2], [0, 1, 0]])
    img = cv2.warpAffine(img, m, (w, h))
    if rng.random() < 0.5:
        rot = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-3, 3), 1.0)
        img = cv2.warpAffine(img, rot, (w, h))
    # Stroke thickness.
    r = rng.random()
    if r < 0.25:
        img = cv2.dilate(img, np.ones((2, 2), np.uint8))
    elif r < 0.4 and allow_thin:
        img = cv2.erode(img, np.ones((2, 2), np.uint8))
    # Elastic-ish horizontal stretch.
    if rng.random() < 0.5:
        img = cv2.resize(img, (max(8, int(w * rng.uniform(0.8, 1.2))), h))
    if rng.random() < 0.4:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 1.0))
    return img


def finish_line(norm: np.ndarray, rng: random.Random) -> np.ndarray:
    """Augment after normalisation: contrast, background noise."""
    if rng.random() < 0.3:
        norm = norm * rng.uniform(0.6, 1.0)
    if rng.random() < 0.3:
        norm = norm + np.random.normal(0, rng.uniform(0.01, 0.06), norm.shape).astype(np.float32)
    return np.clip(norm, 0, 1).astype(np.float32)


def encode(text: str, alphabet: str = CRNN_ALPHABET) -> list[int]:
    return [alphabet.index(c) + 1 for c in text if c in alphabet]


class SyntheticLineDataset(Dataset):
    """Infinite-variety synthetic handwritten text lines (generated on the fly)."""

    def __init__(self, bank: dict, size: int, seed: int | None = None, augment: bool = True):
        self.bank, self.size, self.seed, self.augment = bank, size, seed, augment

    def __len__(self):
        return self.size

    def __getitem__(self, i):
        rng = random.Random(self.seed * 1_000_003 + i if self.seed is not None else None)
        text = random_text(rng)
        img = render_line(text, self.bank, rng)
        if self.augment:
            img = distort_line(img, rng)
        img = normalize_line(img, LINE_HEIGHT, fix_stroke=False)
        if self.augment:
            img = finish_line(img, rng)
        return torch.from_numpy(img)[None], text


# Handwriting-style fonts used as an extra, more varied text source.  Ink Free
# is held out for testing (samples/), so it is never used for training.
FONT_DIRS = [r"C:\Windows\Fonts", "/usr/share/fonts/truetype", "/Library/Fonts"]
TRAIN_FONTS = ["segoepr.ttf", "segoeprb.ttf", "segoesc.ttf", "segoescb.ttf", "LHANDW.TTF",
               "BRADHITC.TTF", "mvboli.ttf", "comic.ttf", "comici.ttf"]


def find_fonts(names=TRAIN_FONTS):
    return [os.path.join(d, n) for d in FONT_DIRS for n in names
            if os.path.exists(os.path.join(d, n))]


class FontLineDataset(Dataset):
    """Lines rendered with handwriting fonts as dark ink on paper, then passed
    through the same to_ink -> normalize_line path used at inference."""

    def __init__(self, fonts: list[str], size: int):
        self.fonts, self.size = fonts, size

    def __len__(self):
        return self.size

    def __getitem__(self, i):
        from PIL import Image, ImageDraw, ImageFont
        rng = random.Random()
        text = random_text(rng)
        font = ImageFont.truetype(rng.choice(self.fonts), rng.randint(28, 72))
        x0, y0, x1, y1 = font.getbbox(text)
        m = rng.randint(4, 20)
        img = Image.new("L", (x1 + 2 * m + 12, max(y1, int(font.size * 1.3)) + 2 * m + 12), 255)
        sw = rng.choice([0, 0, 0, 1, max(1, font.size // 25), max(1, font.size // 16)])
        ImageDraw.Draw(img).text((m + sw, m + sw), text, font=font, fill=rng.randint(0, 90),
                                 stroke_width=sw, stroke_fill=0 if sw else None)
        a = np.asarray(img, np.float32)
        if rng.random() < 0.5:  # paper tint / noise
            a = a * rng.uniform(0.75, 1.0) + np.random.normal(0, rng.uniform(1, 8), a.shape)
        ink = to_ink(np.clip(a, 0, 255).astype(np.uint8), deskew=False)
        ink = distort_line(ink, rng, allow_thin=False)
        img = normalize_line(ink, LINE_HEIGHT)
        return torch.from_numpy(finish_line(img, rng))[None], text


class RealLineDataset(Dataset):
    """Real handwritten lines from a TSV file of ``image_path<TAB>transcription``
    (paths relative to the TSV).  Works for IAM lines once converted."""

    def __init__(self, tsv: str, augment: bool = True):
        base = os.path.dirname(os.path.abspath(tsv))
        self.items = []
        with open(tsv, encoding="utf-8") as f:
            for line in f:
                if "\t" in line:
                    p, t = line.rstrip("\n").split("\t", 1)
                    t = "".join(c for c in t if c in CRNN_ALPHABET).strip()
                    if t:
                        self.items.append((os.path.join(base, p), t))
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, text = self.items[i]
        ink = to_ink(load_gray(path), deskew=False)
        rng = random.Random()
        if self.augment:
            ink = distort_line(ink, rng)
        img = normalize_line(ink, LINE_HEIGHT)
        return torch.from_numpy(img)[None], text


def collate_lines(batch):
    imgs, texts = zip(*batch)
    max_w = max(im.shape[-1] for im in imgs)
    x = torch.zeros(len(imgs), 1, LINE_HEIGHT, max_w)
    widths = []
    for i, im in enumerate(imgs):
        x[i, :, :, : im.shape[-1]] = im
        widths.append(im.shape[-1])
    targets = [torch.tensor(encode(t), dtype=torch.long) for t in texts]
    return (x, torch.cat(targets), torch.tensor([len(t) for t in targets]),
            torch.tensor(widths), list(texts))
