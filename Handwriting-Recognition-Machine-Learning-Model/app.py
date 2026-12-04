"""Handwriting Studio: interactive web interface for the recognisers.

    python app.py                # opens http://127.0.0.1:7860 in your browser
    python app.py --port 8000 --no-browser

Draw with mouse / touch / stylus (pressure-sensitive), drop or paste a photo,
and see live recognition with per-word confidence, dictionary corrections
you can click to change, the image-processing view, and history.
"""

import argparse
import base64
import io
import os
import threading
import time
import webbrowser

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image

from hwr.preprocess import segment_characters, segment_lines, to_ink
from hwr.recognizer import HandwritingRecognizer

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "web")

app = Flask(__name__, static_folder=None)
rec = HandwritingRecognizer()
# Build the dictionary index in the background so the first request is fast.
threading.Thread(target=lambda: rec.lexicon, daemon=True).start()


def decode_image(data_url: str) -> np.ndarray:
    raw = base64.b64decode(data_url.split(",", 1)[-1])
    img = Image.open(io.BytesIO(raw))
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    gray = np.array(img.convert("L"))
    if max(gray.shape) > 2000:  # keep big phone photos fast
        s = 2000 / max(gray.shape)
        gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return gray


def to_data_url(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buf).decode()


def analysis_view(gray: np.ndarray, mode: str):
    """Binarised image with detected lines / characters drawn on it."""
    ink = to_ink(gray, deskew=mode in ("text", "segment"))
    vis = cv2.cvtColor(255 - ink, cv2.COLOR_GRAY2BGR)
    vis = (vis * np.array([0.97, 0.95, 0.93])).astype(np.uint8)  # paper tint
    lines, chars = [], []
    if mode in ("text", "segment"):
        for lb in segment_lines(ink):
            lines.append([lb.x, lb.y, lb.w, lb.h])
            cv2.rectangle(vis, (lb.x - 3, lb.y - 3), (lb.x2 + 3, lb.y2 + 3), (246, 130, 59), 2)
            for b in segment_characters(ink[lb.y:lb.y2, lb.x:lb.x2]):
                x, y = lb.x + b.x, lb.y + b.y
                chars.append([x, y, b.w, b.h])
                cv2.rectangle(vis, (x, y), (x + b.w, y + b.h), (219, 39, 119), 1)
    return to_data_url(vis), lines, chars


@app.get("/")
def index():
    return send_from_directory(WEB, "index.html")


@app.get("/<path:name>")
def static_files(name):
    return send_from_directory(WEB, name)


@app.get("/api/info")
def info():
    def meta(m, keys):
        return {k: m.get(k) for k in keys} if m else None
    return jsonify({
        "cnn": meta(rec.cnn_meta, ["dataset", "test_acc"]),
        "digit": meta(rec.digit_meta, ["dataset", "test_acc"]),
        "crnn": meta(rec.crnn_meta, ["val_cer", "val_wacc"]),
        "dictionary": rec._lexicon not in (None, False),
    })


@app.post("/api/recognize")
def recognize():
    body = request.get_json(force=True)
    mode = body.get("mode", "text")
    use_dict = bool(body.get("dictionary", True))
    gray = decode_image(body["image"])
    if (gray < 200).sum() < 15 and np.median(gray) > 127:
        return jsonify({"empty": True})
    t0 = time.perf_counter()
    out = {"mode": mode, "size": [gray.shape[1], gray.shape[0]]}
    try:
        if mode == "text":
            text, lines = rec.recognize_text(gray, use_lexicon=use_dict, return_details=True)
            out["text"] = text
            out["lines"] = [{"text": ln["text"], "confidence": ln["confidence"],
                             "words": ln["words"],
                             "box": [ln["box"].x, ln["box"].y, ln["box"].w, ln["box"].h]}
                            for ln in lines]
        elif mode == "segment":
            text, boxes = rec.recognize_segmented(gray, return_boxes=True)
            out["text"] = text
            out["lines"] = [{"text": t, "confidence": None, "words":
                             [{"text": w, "confidence": None, "alternatives": [], "chars": []}
                              for w in t.split()]} for t in text.split("\n")]
        else:
            top = rec.recognize_char(gray, top_k=5, digits_only=(mode == "digit"))
            out["text"] = top[0][0]
            out["top"] = top
    except Exception as ex:  # report, keep serving
        return jsonify({"error": str(ex)}), 500
    out["ms"] = round((time.perf_counter() - t0) * 1000)
    out["analysis"], out["line_boxes"], out["char_boxes"] = analysis_view(gray, mode)
    return jsonify(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    url = f"http://{args.host}:{args.port}"
    print(f"Handwriting Studio running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
