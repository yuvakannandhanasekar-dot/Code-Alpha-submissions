"""High-level inference API.

    from hwr.recognizer import HandwritingRecognizer
    r = HandwritingRecognizer()
    r.recognize_char("a.png")       # -> [('a', 0.97), ('q', 0.01), ...]
    r.recognize_segmented("w.png")  # CNN on segmented characters -> text
    r.recognize_text("page.png")    # CRNN line by line + dictionary -> text
"""

from __future__ import annotations

import os

import cv2
import numpy as np
import torch

from .lexicon import Lexicon, decode_line
from .models import load_checkpoint
from .preprocess import (LINE_HEIGHT, Box, load_gray, normalize_line, segment_characters,
                         segment_lines, to_ink, to_mnist, word_breaks)

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


# EMNIST-balanced has one class for each of these upper/lowercase pairs.
_MERGED = set("CIJKLMOPSUVWXYZ")
_LOWER_ONLY = set("abdefghnqrt")
_DIGIT_AS_LETTER = {"0": "o", "1": "l", "5": "s"}


def fix_case(word: str) -> str:
    """Use word context to undo EMNIST-balanced merges: in a word that is
    mostly letters, digits that look like letters become letters, and merged
    letters become lowercase when the word has lowercase letters
    (keeping a capital first letter)."""
    letters = sum(c.isalpha() for c in word)
    digits = sum(c.isdigit() for c in word)
    if letters == 0 or digits > letters:
        return word
    chars = [(_DIGIT_AS_LETTER.get(c, c) if c.isdigit() else c) for c in word]
    if any(c in _LOWER_ONLY for c in chars) or (len(chars) > 1 and
                                                 any(c.islower() for c in chars)):
        chars = [c.lower() if (c in _MERGED and i > 0) or c.islower() else c
                 for i, c in enumerate(chars)]
        # A dotted i is often classified as the merged I/J classes; inside a
        # lowercase word "i" is far more likely than "j".
        chars = [("i" if c == "j" and 0 < i < len(chars) - 1 else c) for i, c in enumerate(chars)]
    elif chars and all(c.isupper() or c in _MERGED for c in chars if c.isalpha()):
        chars = [_DIGIT_AS_LETTER.get(c, c).upper() for c in chars]
    return "".join(chars)


_TTA = [("rot", 6), ("rot", -6), ("scale", 0.88), ("thick", 0), ("shift", 1)]


def _tta_views(x: torch.Tensor):
    import torch.nn.functional as F
    for kind, v in _TTA:
        if kind == "thick":
            yield F.max_pool2d(x, 3, 1, 1) * 0.5 + x * 0.5
        elif kind == "shift":
            yield torch.roll(x, shifts=(v, -v), dims=(2, 3))
        else:
            a = np.radians(v) if kind == "rot" else 0.0
            sc = v if kind == "scale" else 1.0
            theta = torch.tensor([[np.cos(a) / sc, -np.sin(a) / sc, 0],
                                  [np.sin(a) / sc, np.cos(a) / sc, 0]], dtype=torch.float32)
            grid = F.affine_grid(theta.expand(len(x), 2, 3), x.shape, align_corners=False)
            yield F.grid_sample(x, grid, align_corners=False)


def _default(name):
    p = os.path.join(MODELS_DIR, name)
    return p if os.path.exists(p) else None


class HandwritingRecognizer:
    def __init__(self, char_model: str | None = None, crnn_model: str | None = None,
                 digit_model: str | None = None, device: str = "cpu"):
        self.device = device
        char_model = char_model or _default("cnn_emnist-balanced.pt")
        digit_model = digit_model or _default("cnn_mnist.pt")
        crnn_model = crnn_model or _default("crnn.pt")
        self.cnn = self.cnn_meta = self.digit = self.digit_meta = self.crnn = self.crnn_meta = None
        if char_model:
            self.cnn, self.cnn_meta = load_checkpoint(char_model, device)
        if digit_model:
            self.digit, self.digit_meta = load_checkpoint(digit_model, device)
        if crnn_model:
            self.crnn, self.crnn_meta = load_checkpoint(crnn_model, device)
        self._lexicon = None

    @property
    def lexicon(self) -> Lexicon | None:
        """English dictionary used to correct CRNN readings (built on first use)."""
        if self._lexicon is None:
            try:
                self._lexicon = Lexicon()
            except FileNotFoundError:
                self._lexicon = False
        return self._lexicon or None

    # ------------------------------------------------------------------ chars
    def _model(self, digits_only):
        model, meta = (self.digit, self.digit_meta) if digits_only else (self.cnn, self.cnn_meta)
        if model is None:
            model, meta = (self.cnn, self.cnn_meta) if digits_only else (self.digit, self.digit_meta)
        if model is None:
            raise RuntimeError("No CNN model found - run train_cnn.py first.")
        return model, meta

    def _classify(self, crops: list[np.ndarray], digits_only=False, tta=False):
        model, meta = self._model(digits_only)
        x = torch.from_numpy(np.stack([to_mnist(c, meta["style"]) for c in crops])[:, None])
        with torch.no_grad():
            probs = model(x.to(self.device)).softmax(-1)
            if tta:  # average over small geometric / stroke variations
                probs = probs + sum(model(v.to(self.device)).softmax(-1) for v in _tta_views(x))
                probs = probs / (1 + len(_TTA))
        return probs.cpu().numpy(), meta["classes"]

    def recognize_char(self, image, top_k: int = 5, digits_only: bool = False):
        """Classify an image that contains one character (with test-time
        augmentation).  Returns [(label, probability)], where letters that
        EMNIST-balanced cannot tell apart by shape are shown as e.g. 'O/o'."""
        ink = to_ink(load_gray(image), deskew=False)
        probs, classes = self._classify([ink], digits_only, tta=True)
        order = probs[0].argsort()[::-1][:top_k]
        merged = not digits_only and self.cnn_meta.get("dataset") in ("emnist-balanced", "emnist-bymerge")
        return [((f"{classes[i]}/{classes[i].lower()}" if merged and classes[i] in _MERGED
                  else classes[i]), float(probs[0][i])) for i in order]

    def recognize_segmented(self, image, digits_only: bool = False, return_boxes=False):
        """Segment lines -> characters with image processing, classify each
        character with the CNN, insert spaces at large gaps."""
        ink = to_ink(load_gray(image))
        out_lines, all_boxes = [], []
        for lb in segment_lines(ink):
            line = ink[lb.y:lb.y2, lb.x:lb.x2]
            boxes = segment_characters(line)
            if not boxes:
                continue
            crops = [line[b.y:b.y2, b.x:b.x2] for b in boxes]
            probs, classes = self._classify(crops, digits_only)
            chars = [classes[i] for i in probs.argmax(1)]
            breaks = word_breaks(boxes)
            text = chars[0] + "".join((" " if br else "") + c for br, c in zip(breaks, chars[1:]))
            if not digits_only and self.cnn_meta.get("dataset") in ("emnist-balanced", "emnist-bymerge"):
                text = " ".join(fix_case(w) for w in text.split(" "))
            out_lines.append(text)
            all_boxes += [Box(lb.x + b.x, lb.y + b.y, b.w, b.h) for b in boxes]
        text = "\n".join(out_lines)
        return (text, all_boxes) if return_boxes else text

    # ------------------------------------------------------------------- CRNN
    def recognize_line_ink(self, line_ink: np.ndarray, use_lexicon: bool = True) -> dict:
        """CRNN on one white-on-black line crop -> decode_line() dict."""
        if self.crnn is None:
            raise RuntimeError("No CRNN model found - run train_crnn.py first.")
        img = normalize_line(line_ink, LINE_HEIGHT)
        x = torch.from_numpy(img)[None, None].to(self.device)
        with torch.no_grad():
            logits = self.crnn(x)[0].cpu()
        return decode_line(logits, self.crnn_meta["alphabet"],
                           self.lexicon if use_lexicon else None)

    def recognize_text(self, image, use_lexicon: bool = True, return_details=False):
        """Recognise words / sentences / paragraphs: split into lines, then
        run the CRNN on each whole line (no character segmentation needed),
        then correct words with the dictionary."""
        ink = to_ink(load_gray(image))
        lines = []
        for lb in segment_lines(ink):
            res = self.recognize_line_ink(ink[lb.y:lb.y2, lb.x:lb.x2], use_lexicon)
            if res["text"]:
                res["box"] = lb
                lines.append(res)
        result = "\n".join(r["text"] for r in lines)
        return (result, lines) if return_details else result

    # ------------------------------------------------------------------ debug
    def debug_image(self, image, path: str):
        """Save a visualisation of the pre-processing and segmentation."""
        gray = load_gray(image)
        ink = to_ink(gray)
        vis = cv2.cvtColor(255 - ink, cv2.COLOR_GRAY2BGR)
        for lb in segment_lines(ink):
            cv2.rectangle(vis, (lb.x, lb.y), (lb.x2, lb.y2), (255, 120, 0), 2)
            line = ink[lb.y:lb.y2, lb.x:lb.x2]
            for b in segment_characters(line):
                cv2.rectangle(vis, (lb.x + b.x, lb.y + b.y), (lb.x + b.x2, lb.y + b.y2),
                              (0, 0, 255), 1)
        cv2.imwrite(path, vis)
        return path
