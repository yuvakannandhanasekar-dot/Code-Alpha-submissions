"""Prognos: web interface for disease prediction.

    python app.py                 # http://127.0.0.1:5050, production server (waitress)
    python app.py --open          # ... and open the browser
    python app.py --dev           # Flask development server with auto-reload
    python app.py --host 0.0.0.0  # reachable from other devices on your network

On first start, any missing model is trained automatically (about a minute).
Everything runs locally: uploaded reports are read in memory, never stored or sent anywhere.
"""
from __future__ import annotations

import argparse
import logging
import threading
import time
import webbrowser
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException

import report_parser
from service import DATASETS, MODELS_DIR, Engine

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
MAX_UPLOAD_MB = 15
VERSION = "1.0.0"

log = logging.getLogger("prognos")


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def ensure_models() -> None:
    """Train any model that is not on disk yet, so a fresh checkout just works."""
    missing = [d for d in DATASETS if not (MODELS_DIR / f"{d}.joblib").exists()]
    if not missing:
        return
    log.warning("No trained model for %s; training now (about a minute)...", ", ".join(missing))
    import train
    for name in missing:
        train.run_dataset(name, list(train.model_zoo(1.0)))
    log.warning("Training finished.")


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
def create_app(engine: Engine | None = None) -> Flask:
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
    app.config["JSON_SORT_KEYS"] = False
    eng = engine or Engine()
    features = {n: b["features"] for n, b in eng.bundles.items()}
    started = time.time()

    def body() -> dict:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise BadInput("Request body must be a JSON object.")
        return data

    def values_of(data: dict, key: str = "values") -> dict:
        v = data.get(key) or {}
        if not isinstance(v, dict):
            raise BadInput(f"'{key}' must be an object of feature: number.")
        return v

    def dataset_of(data: dict) -> str:
        name = data.get("dataset")
        if name not in eng.bundles:
            raise BadInput(f"'dataset' must be one of {sorted(eng.bundles)}.")
        return name

    # ---- pages -------------------------------------------------------------
    @app.get("/")
    def index():
        return send_from_directory(WEB, "index.html")

    @app.get("/web/<path:name>")
    def static_files(name: str):
        resp = send_from_directory(WEB, name)
        resp.headers["Cache-Control"] = "no-cache"
        return resp

    @app.get("/favicon.ico")
    def favicon():
        return send_from_directory(WEB, "favicon.svg", mimetype="image/svg+xml")

    # ---- API ---------------------------------------------------------------
    @app.get("/api/health")
    def health():
        return jsonify(status="ok", version=VERSION, models=sorted(eng.bundles),
                       uptimeSeconds=round(time.time() - started))

    @app.get("/api/meta")
    def meta():
        return jsonify(eng.meta())

    @app.post("/api/predict")
    def predict():
        data = body()
        return jsonify(eng.predict(dataset_of(data), values_of(data)))

    @app.post("/api/screen")
    def screen():
        data = body()
        return jsonify({n: eng.predict(n, values_of(data, n)) for n in eng.bundles})

    @app.post("/api/sweep")
    def sweep():
        data = body()
        name = dataset_of(data)
        feature = data.get("feature")
        if feature not in features[name]:
            raise BadInput(f"'feature' must be one of the {name} features.")
        return jsonify(eng.sweep(name, values_of(data), feature))

    @app.post("/api/parse")
    def parse():
        if "file" in request.files:
            f = request.files["file"]
            raw = f.read()
            if not raw:
                raise BadInput("The uploaded file is empty.")
            try:
                text, source = report_parser.extract_text(f.filename or "upload.txt", raw)
            except ValueError as e:
                raise BadInput(str(e)) from None
            except Exception as e:  # corrupt PDF / image
                log.exception("could not read upload")
                raise BadInput(f"Could not read this file ({type(e).__name__}). "
                               "Try a PDF with text, a clear photo, or paste the text.") from None
        else:
            text, source = str(body().get("text") or ""), "text"
        if not text.strip():
            raise BadInput("No text found. For a scanned PDF, upload a photo of the page instead.")
        return jsonify(report_parser.parse(text, source, features).to_dict())

    # ---- errors: always JSON for the API ------------------------------------
    @app.errorhandler(BadInput)
    def bad_input(e: BadInput):
        return jsonify(error=str(e)), 400

    @app.errorhandler(413)
    def too_large(_):
        return jsonify(error=f"File is larger than {MAX_UPLOAD_MB} MB."), 413

    @app.errorhandler(HTTPException)
    def http_error(e: HTTPException):
        if request.path.startswith("/api/"):
            return jsonify(error=e.description), e.code
        return e

    @app.errorhandler(Exception)
    def crash(e: Exception):
        log.exception("unhandled error on %s", request.path)
        return jsonify(error="Internal error; see the server log."), 500

    return app


class BadInput(Exception):
    pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5050)
    parser.add_argument("--open", action="store_true", help="open the browser")
    parser.add_argument("--dev", action="store_true", help="Flask dev server with auto-reload")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    ensure_models()
    app = create_app()
    url = f"http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}"
    log.info("Prognos %s ready at %s  (Ctrl+C to stop)", VERSION, url)
    if args.open:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()

    if args.dev:
        app.run(host=args.host, port=args.port, debug=True)
        return
    try:
        from waitress import serve
    except ImportError:
        log.warning("waitress not installed; using the Flask development server.")
        app.run(host=args.host, port=args.port)
    else:
        serve(app, host=args.host, port=args.port, threads=8)


if __name__ == "__main__":
    main()
