"""Prediction engine shared by the web app and scripts.

For one patient it returns:
  * probability of disease, risk band, and the decision at the model's tuned threshold
  * per-feature contributions: how much the probability changes when that value is
    replaced by the typical (median / most common) value of the training cohort
  * reference-band flags for each lab value
  * "what if" estimates: probability if each modifiable value were brought into range
"""
from __future__ import annotations

import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import clinical

MODELS_DIR = Path(__file__).resolve().parent / "models"
DATASETS = ("heart", "diabetes", "breast_cancer")


def risk_band(p: float) -> str:
    return "low" if p < 0.2 else "moderate" if p < 0.5 else "high" if p < 0.8 else "very high"


def band_of(value: float, spec: list[dict] | None) -> dict | None:
    if not spec or value is None:
        return None
    for b in spec:
        if b["upTo"] is None or value < b["upTo"]:
            return {"label": b["label"], "tone": b["tone"]}
    return None


class Engine:
    def __init__(self, models_dir: Path = MODELS_DIR):
        self.bundles = {}
        for name in DATASETS:
            path = models_dir / f"{name}.joblib"
            if path.exists():
                self.bundles[name] = joblib.load(path)
        if not self.bundles:
            raise FileNotFoundError(f"No models in {models_dir}; run python train.py first.")
        self.fields = {n: clinical.field_spec(b) for n, b in self.bundles.items()}
        self.baseline = {
            n: {f["key"]: f["default"] for f in self.fields[n]} for n in self.bundles
        }
        self.presets = {n: self._presets(n) for n in self.bundles}

    def _presets(self, name: str) -> list[dict]:
        """Typical patient of each class (median numerics, most common categoricals)."""
        try:
            import datasets
            ds = datasets.load(name)
        except Exception:
            return []
        out = []
        for cls, label in ((0, f"Typical {ds.target_names[0]}"), (1, f"Typical {ds.target_names[1]}")):
            sub = ds.X[ds.y == cls]
            vals = {}
            for f in ds.features:
                col = sub[f].dropna()
                v = col.mode().iloc[0] if f in ds.categorical or col.nunique() <= 4 else col.median()
                vals[f] = round(float(v), 4)
            out.append({"label": label, "values": vals})
        return out

    # ------------------------------------------------------------------ #
    def meta(self) -> dict:
        out = {}
        for n, b in self.bundles.items():
            m = b["metrics"]
            out[n] = {
                "title": b["title"],
                "model": b["model_name"],
                "targetNames": list(b["target_names"]),
                "threshold": b.get("threshold", 0.5),
                "nPatients": b.get("n_patients"),
                "prevalence": b.get("prevalence"),
                "note": clinical.NOTES.get(n, ""),
                "metrics": {
                    "cvAuc": m.get("cv_roc_auc"),
                    "testAuc": m.get("test_roc_auc"),
                    "accuracy": m.get("tuned_accuracy", m.get("test_accuracy")),
                    "recall": m.get("tuned_recall", m.get("test_recall")),
                    "specificity": m.get("tuned_specificity", m.get("test_specificity")),
                },
                "fields": self.fields[n],
                "presets": self.presets[n],
            }
        return out

    # ------------------------------------------------------------------ #
    def _frame(self, name: str, rows: list[dict]) -> pd.DataFrame:
        feats = self.bundles[name]["features"]
        df = pd.DataFrame(rows).reindex(columns=feats)
        return df.apply(pd.to_numeric, errors="coerce").astype(float)

    def _proba(self, name: str, rows: list[dict]) -> np.ndarray:
        return self.bundles[name]["pipeline"].predict_proba(self._frame(name, rows))[:, 1]

    def predict(self, name: str, values: dict) -> dict:
        if name not in self.bundles:
            raise KeyError(f"unknown dataset {name!r}")
        b = self.bundles[name]
        feats = b["features"]
        clean = {}
        for k, v in values.items():
            if k in feats and v not in (None, ""):
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fv):
                    clean[k] = fv
        provided = [f for f in feats if f in clean]

        # Batch: [patient, patient with feature i set to typical, ..., what-ifs]
        rows = [clean]
        for f in provided:
            rows.append({**clean, f: self.baseline[name][f]})
        whatifs = []
        for f, target in clinical.MODIFIABLE.get(name, {}).items():
            if f in clean and clean[f] > target:
                whatifs.append((f, target))
                rows.append({**clean, f: target})
        if len(whatifs) > 1:
            rows.append({**clean, **{f: t for f, t in whatifs}})

        probs = self._proba(name, rows)
        p = float(probs[0])
        contribs = []
        for i, f in enumerate(provided, start=1):
            contribs.append({"feature": f, "value": clean[f],
                             "typical": self.baseline[name][f],
                             "delta": p - float(probs[i])})
        contribs.sort(key=lambda c: -abs(c["delta"]))

        base = 1 + len(provided)
        what_if = [{"feature": f, "from": clean[f], "to": t, "probability": float(probs[base + j])}
                   for j, (f, t) in enumerate(whatifs)]
        if len(whatifs) > 1:
            what_if.append({"feature": "all", "probability": float(probs[-1]),
                            "changes": [{"feature": f, "from": clean[f], "to": t} for f, t in whatifs]})

        spec = {f["key"]: f for f in self.fields[name]}
        flags = {}
        for f in provided:
            band = band_of(clean[f], spec[f].get("bands"))
            if band:
                flags[f] = band
        if name == "heart" and "thalach" in clean and "age" in clean:
            expected = 220 - clean["age"]
            pct = clean["thalach"] / expected
            flags["thalach"] = {"label": f"{pct:.0%} of age-predicted max",
                                "tone": "ok" if pct >= 0.85 else "warn"}

        thr = b.get("threshold", 0.5)
        return {
            "dataset": name,
            "probability": p,
            "band": risk_band(p),
            "threshold": thr,
            "positive": p >= thr,
            "label": b["target_names"][int(p >= thr)],
            "contributions": contribs,
            "whatIf": what_if,
            "flags": flags,
            "imputed": [f for f in feats if f not in clean],
            "completeness": len(provided) / len(feats),
        }

    def sweep(self, name: str, values: dict, feature: str, n: int = 40) -> dict:
        """Probability as one feature moves across its range, others fixed: for the curve."""
        spec = {f["key"]: f for f in self.fields[name]}[feature]
        if spec["kind"] == "select":
            xs = [o["value"] for o in spec["options"]]
        else:
            xs = list(np.linspace(spec["min"], spec["max"], n))
        clean = {k: v for k, v in values.items() if v not in (None, "")}
        probs = self._proba(name, [{**clean, feature: x} for x in xs])
        return {"feature": feature, "x": [float(x) for x in xs], "p": [float(v) for v in probs]}
