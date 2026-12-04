"""Predict the probability of disease for a patient with a trained model.

Examples:
    # key=value pairs; any feature left out is imputed by the model (training median/mode)
    python predict.py heart age=63 sex=1 cp=4 trestbps=145 chol=233 thalach=150 exang=1 oldpeak=2.3

    # a JSON file holding one patient object, or a list of them
    python predict.py diabetes --json patients.json

    # a CSV file with one patient per row (columns = feature names)
    python predict.py breast_cancer --csv biopsies.csv

    # answer a prompt for each feature
    python predict.py diabetes --interactive

    # list the features a model expects
    python predict.py heart --features

Not a medical device: output is a statistical estimate for study purposes only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODELS_DIR = Path(__file__).resolve().parent / "models"


def load_bundle(dataset: str) -> dict:
    path = MODELS_DIR / f"{dataset}.joblib"
    if not path.exists():
        sys.exit(f"No trained model at {path}. Run: python train.py --datasets {dataset}")
    return joblib.load(path)


def risk_band(p: float) -> str:
    if p < 0.2:
        return "LOW"
    if p < 0.5:
        return "MODERATE"
    if p < 0.8:
        return "HIGH"
    return "VERY HIGH"


def to_frame(records: list[dict], bundle: dict) -> pd.DataFrame:
    features = bundle["features"]
    unknown = sorted({k for r in records for k in r} - set(features))
    if unknown:
        sys.exit(f"Unknown feature(s): {', '.join(unknown)}\n"
                 f"Expected: {', '.join(features)}")
    df = pd.DataFrame(records).reindex(columns=features)
    return df.apply(pd.to_numeric, errors="raise").astype(float)


def parse_pairs(pairs: list[str]) -> dict:
    record = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep:
            sys.exit(f"Expected feature=value, got {pair!r}")
        record[key.strip()] = float(value)
    return record


def prompt_patient(bundle: dict) -> dict:
    print("Enter a value for each feature (blank = unknown, imputed by the model).")
    record = {}
    for f in bundle["features"]:
        hint = bundle["descriptions"].get(f, "")
        med = bundle["feature_medians"].get(f)
        suffix = f" [median {med:g}]" if med is not None and not np.isnan(med) else ""
        raw = input(f"  {f} - {hint}{suffix}: ").strip()
        if raw:
            record[f] = float(raw)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=["heart", "diabetes", "breast_cancer"])
    parser.add_argument("values", nargs="*", help="feature=value pairs")
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--json", type=Path, help="JSON file: one patient object or a list")
    src.add_argument("--csv", type=Path, help="CSV file: one patient per row")
    src.add_argument("--interactive", action="store_true")
    parser.add_argument("--features", action="store_true", help="list expected features and exit")
    parser.add_argument("--threshold", type=float, default=None,
                        help="probability above which a patient is flagged "
                             "(default: the model's tuned cut-off)")
    args = parser.parse_args()

    bundle = load_bundle(args.dataset)

    if args.features:
        print(f"{bundle['title']} - model: {bundle['model_name']}")
        for f in bundle["features"]:
            print(f"  {f:<28} {bundle['descriptions'].get(f, '')}")
        return

    if args.json:
        data = json.loads(args.json.read_text())
        records = data if isinstance(data, list) else [data]
    elif args.csv:
        records = pd.read_csv(args.csv).to_dict(orient="records")
    elif args.interactive:
        records = [prompt_patient(bundle)]
    elif args.values:
        records = [parse_pairs(args.values)]
    else:
        parser.error("give feature=value pairs, --json, --csv or --interactive")

    if args.threshold is None:
        args.threshold = bundle.get("threshold", 0.5)
    X = to_frame(records, bundle)
    proba = bundle["pipeline"].predict_proba(X)[:, 1]
    neg, pos = bundle["target_names"]
    m = bundle["metrics"]

    print(f"\n{bundle['title']}  |  model: {bundle['model_name']}  "
          f"(test ROC-AUC {m['test_roc_auc']:.3f}, recall {m.get('tuned_recall', m['test_recall']):.3f}, "
          f"cut-off {args.threshold:.2f})")
    for i, p in enumerate(proba):
        missing = X.columns[X.iloc[i].isna()].tolist()
        label = pos if p >= args.threshold else neg
        print(f"\nPatient {i + 1}: P({pos}) = {p:.1%}  ->  {risk_band(p)} risk  "
              f"[predicted: {label}]")
        if missing:
            print(f"  imputed {len(missing)} missing feature(s): {', '.join(missing)}")
    print("\nNote: a statistical estimate from a small public dataset, not a diagnosis.")


if __name__ == "__main__":
    main()
