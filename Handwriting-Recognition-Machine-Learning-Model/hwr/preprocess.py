"""Image-processing pipeline.

Every model in this project is trained on white ink on a black background
(the MNIST / EMNIST convention).  Real photos and scans are dark ink on a
light page, so everything goes through :func:`to_ink` first:

    load -> grayscale -> denoise -> illumination flattening -> Otsu
    binarisation -> invert -> (optional) deskew

then is segmented into lines / words / characters and normalised to the
exact geometry each model was trained on.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

LINE_HEIGHT = 32  # CRNN input height


# --------------------------------------------------------------------------
# Loading and binarisation
# --------------------------------------------------------------------------
def load_gray(src) -> np.ndarray:
    """Load a path / PIL image / numpy array as a uint8 grayscale array."""
    if isinstance(src, str):
        img = cv2.imdecode(np.fromfile(src, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {src}")
    else:
        img = np.asarray(src)
    if img.ndim == 3:
        if img.shape[2] == 4:  # transparent background -> white
            alpha = img[:, :, 3:4].astype(np.float32) / 255.0
            img = (img[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
        img = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def to_ink(gray: np.ndarray, deskew: bool = True) -> np.ndarray:
    """Return a uint8 image with white ink (255) on a black background (0)."""
    g = gray.copy()
    # Ink is the minority: if the image is mostly bright, ink is dark -> invert.
    if np.median(g) > 127:
        g = 255 - g
    # Flatten uneven lighting (shadows on phone photos) with a morphological
    # top-hat: the background is estimated by an opening whose kernel is
    # several times wider than the pen stroke, so strokes of any thickness
    # survive intact (a fixed-size blur hollows out thick marker strokes).
    if min(g.shape) >= 60:
        _, rough = cv2.threshold(cv2.GaussianBlur(g, (5, 5), 0), 0, 255,
                                 cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        sw = stroke_width(rough) or 3.0
        k = int(min(151, max(15, 4 * sw))) | 1
        scale = 1.0
        if max(g.shape) > 1600:  # keep the opening fast on large photos
            scale = 1600 / max(g.shape)
        small = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) \
            if scale < 1 else g
        ks = max(5, int(k * scale) | 1)
        bg = cv2.morphologyEx(small, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks)))
        bg = cv2.GaussianBlur(bg, (ks, ks), 0)
        if scale < 1:
            bg = cv2.resize(bg, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_LINEAR)
        g = cv2.subtract(g, bg)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    if g.max() == 0:
        return g
    _, mask = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Remove speckle noise: tiny connected components.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    min_area = max(3, int(mask.size * 1e-5))
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    mask = np.where(keep[labels], 255, 0).astype(np.uint8)
    if deskew:
        mask = deskew_image(mask)
    return mask


def deskew_image(ink: np.ndarray, max_angle: float = 15.0) -> np.ndarray:
    """Rotate so text lines are horizontal (projection-profile search)."""
    if ink.max() == 0 or ink.shape[0] < 40:
        return ink
    small = ink
    scale = 1.0
    if max(ink.shape) > 800:
        scale = 800 / max(ink.shape)
        small = cv2.resize(ink, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = small.shape
    best, best_angle = -1.0, 0.0
    for angle in np.arange(-max_angle, max_angle + 0.01, 1.0):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        rot = cv2.warpAffine(small, m, (w, h))
        score = float(np.var(rot.sum(axis=1)))
        if score > best:
            best, best_angle = score, angle
    if abs(best_angle) < 1.0:
        return ink
    h, w = ink.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), best_angle, 1.0)
    return cv2.warpAffine(ink, m, (w, h))


# --------------------------------------------------------------------------
# Stroke-width normalisation (makes thin pen strokes look like EMNIST)
# --------------------------------------------------------------------------
def stroke_width(ink: np.ndarray) -> float:
    mask = (ink > 127).astype(np.uint8)
    if mask.sum() == 0:
        return 0.0
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    # For a stroke of width w the distance values are ~uniform on (0, w/2].
    return float(4.0 * dist[mask > 0].mean())


def normalize_stroke(ink: np.ndarray, target: float) -> np.ndarray:
    sw = stroke_width(ink)
    if sw <= 0:
        return ink
    if sw < target * 0.8:
        k = int(round(target - sw))
        if k >= 1:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k + 1, k + 1))
            ink = cv2.dilate(ink, kernel)
    elif sw > target * 1.8:
        k = int(round((sw - target) / 2))
        if k >= 1:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k + 1, k + 1))
            eroded = cv2.erode(ink, kernel)
            if eroded.max() > 0:
                ink = eroded
    return ink


# --------------------------------------------------------------------------
# Segmentation
# --------------------------------------------------------------------------
@dataclass
class Box:
    x: int
    y: int
    w: int
    h: int

    @property
    def x2(self):
        return self.x + self.w

    @property
    def y2(self):
        return self.y + self.h


def segment_lines(ink: np.ndarray, min_height: int = 5) -> list[Box]:
    """Split a page into text lines using the horizontal projection profile."""
    rows = (ink > 0).sum(axis=1).astype(np.float32)
    if rows.max() == 0:
        return []
    k = max(3, ink.shape[0] // 100)
    rows = np.convolve(rows, np.ones(k) / k, mode="same")
    on = rows > max(1.0, rows.max() * 0.02)
    bands, start = [], None
    for y, v in enumerate(np.append(on, False)):
        if v and start is None:
            start = y
        elif not v and start is not None:
            bands.append([start, y])
            start = None
    if not bands:
        return []
    # Bands with little ink or height (descender tails, i-dots, accents that
    # the profile split off) are attached to the nearest real text line.
    mass = np.array([(ink[a:b] > 0).sum() for a, b in bands], float)
    height = np.array([b - a for a, b in bands], float)
    strong = mass >= 0.2 * mass.max()
    ref_h = np.median(height[strong])
    major = strong | (height >= 0.5 * ref_h)
    lines = [list(bands[i]) for i in range(len(bands)) if major[i]]
    for i in np.where(~major)[0]:
        a, b = bands[i]
        gaps = [max(la - b, a - lb, 0) for la, lb in lines]
        j = int(np.argmin(gaps))
        if gaps[j] <= 0.8 * (lines[j][1] - lines[j][0]):
            lines[j] = [min(a, lines[j][0]), max(b, lines[j][1])]
        elif b - a >= min_height:
            lines.append([a, b])
    lines.sort()
    boxes = []
    for a, b in lines:
        cols = np.where((ink[a:b] > 0).any(axis=0))[0]
        if len(cols):
            boxes.append(Box(int(cols[0]), int(a), int(cols[-1] - cols[0] + 1), int(b - a)))
    return boxes


def segment_characters(ink: np.ndarray) -> list[Box]:
    """Connected components, merged when they overlap horizontally
    (dots of i / j, broken strokes), sorted left to right."""
    n, _, stats, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    boxes = [Box(*map(int, stats[i, :4])) for i in range(1, n)]
    if not boxes:
        return []
    med_h = np.median([b.h for b in boxes])
    boxes = [b for b in boxes if b.h * b.w > 4 or b.h > 0.2 * med_h]

    def union(a: Box, b: Box) -> Box:
        x, y = min(a.x, b.x), min(a.y, b.y)
        return Box(x, y, max(a.x2, b.x2) - x, max(a.y2, b.y2) - y)

    # Small marks (i / j dots, accents) that sit above or below a letter
    # join the letter whose centre is horizontally closest.
    big = [b for b in boxes if b.h >= 0.4 * med_h]
    small = [b for b in boxes if b.h < 0.4 * med_h]
    for s in small:
        cx = s.x + s.w / 2
        near = [i for i, b in enumerate(big) if b.x - 0.3 * b.w <= cx <= b.x2 + 0.3 * b.w
                and (s.y2 <= b.y + 0.3 * b.h or s.y >= b.y2 - 0.3 * b.h)]
        if near:
            i = min(near, key=lambda i: abs(big[i].x + big[i].w / 2 - cx))
            big[i] = union(big[i], s)
        else:
            big.append(s)  # e.g. a full stop or comma: keep it on its own
    boxes = sorted(big, key=lambda b: b.x)

    # Strokes of one character broken into pieces that overlap horizontally.
    merged: list[Box] = []
    for b in boxes:
        if merged:
            m = merged[-1]
            overlap = min(m.x2, b.x2) - max(m.x, b.x)
            if overlap > 0.5 * min(m.w, b.w):
                merged[-1] = union(m, b)
                continue
        merged.append(b)
    return merged


def word_breaks(boxes: list[Box]) -> list[bool]:
    """For each gap between consecutive character boxes: is it a word gap?
    A word gap is wide relative to the typical character height and to the
    typical gap between letters."""
    if len(boxes) < 2:
        return []
    gaps = np.array([boxes[i + 1].x - boxes[i].x2 for i in range(len(boxes) - 1)], float)
    char_h = float(np.median([b.h for b in boxes]))
    thresh = 0.45 * char_h
    if len(gaps) >= 3:
        thresh = max(thresh, 2.5 * max(np.median(gaps), 1.0))
    return list(gaps > thresh)


# --------------------------------------------------------------------------
# Model-specific normalisation
# --------------------------------------------------------------------------
def to_mnist(char_ink: np.ndarray, style: str = "emnist") -> np.ndarray:
    """Normalise one character crop (white on black) to a 28x28 float image.

    style="mnist": fit in 20x20, centre by centre of mass (MNIST recipe).
    style="emnist": fit in 24x24 with 2 px border, centred (EMNIST recipe).
    """
    ys, xs = np.where(char_ink > 0)
    if len(ys) == 0:
        return np.zeros((28, 28), np.float32)
    crop = char_ink[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    h, w = crop.shape
    # Stroke width of EMNIST/MNIST digits is roughly 12% of glyph height.
    crop = normalize_stroke(crop, target=max(2.0, 0.12 * max(h, w)))
    side = max(h, w)
    sq = np.zeros((side, side), np.uint8)
    sq[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = crop
    fit = 20 if style == "mnist" else 24
    sq = cv2.resize(sq, (fit, fit), interpolation=cv2.INTER_AREA)
    out = np.zeros((28, 28), np.float32)
    o = (28 - fit) // 2
    out[o:o + fit, o:o + fit] = sq
    if style == "mnist":
        m = cv2.moments(out)
        if m["m00"] > 0:
            dx = 14 - m["m10"] / m["m00"]
            dy = 14 - m["m01"] / m["m00"]
            out = cv2.warpAffine(out, np.float32([[1, 0, dx], [0, 1, dy]]), (28, 28))
    return np.clip(out / 255.0, 0, 1).astype(np.float32)


def normalize_line(line_ink: np.ndarray, height: int = LINE_HEIGHT,
                   fix_stroke: bool = True) -> np.ndarray:
    """Crop a white-on-black text line to its content, pad, and scale to
    ``height`` keeping the aspect ratio.  Shared by CRNN training and
    inference so both see identical geometry.  Returns float32 in [0, 1]."""
    ys, xs = np.where(line_ink > 20)
    if len(ys) == 0:
        return np.zeros((height, height), np.float32)
    crop = line_ink[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    h, w = crop.shape
    if fix_stroke:
        crop = normalize_stroke(crop, target=max(1.5, 0.075 * h))
    pad = max(2, int(0.12 * h))
    crop = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    h, w = crop.shape
    new_w = max(height, int(round(w * height / h)))
    out = cv2.resize(crop, (new_w, height), interpolation=cv2.INTER_AREA)
    return (out.astype(np.float32) / 255.0).clip(0, 1)
