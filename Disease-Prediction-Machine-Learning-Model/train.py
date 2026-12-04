"""Train and compare SVM, Logistic Regression, Random Forest, XGBoost and their
soft-voting ensemble on each dataset.

For every dataset:
  1. Stratified 80/20 train/test split (the test set is never used for any choice).
  2. Each algorithm: grid search, 5-fold stratified CV on the training set, ROC-AUC.
     Preprocessing sits inside the pipeline, so it is fitted on training folds only.
  3. Ensemble: soft vote (average probability) of the four tuned pipelines.
  4. Pick the best of the five by cross-validated ROC-AUC (the ensemble wins near-ties
     within 0.002, since it has lower variance).
  5. Tune its decision threshold on out-of-fold training predictions
     (Youden's J = sensitivity + specificity - 1) instead of assuming 0.5.
  6. Report every model on the test set, at 0.5 and (for the winner) the tuned threshold.
  7. Refit the winner on all patients (train + test) and save it for the app:
     the reported numbers come from the train-only fit, the deployed model sees 25 % more data.
  8. Save ROC curves, confusion matrix and permutation feature importance.

Usage:
    python train.py                       # all datasets, all models + ensemble
    python train.py --datasets heart diabetes --models xgboost svm
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import VotingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline

import datasets
from models import SEED, make_preprocessor, model_zoo

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
OUT_DIR = ROOT / "outputs"


def metrics_at(y, proba, threshold: float) -> dict[str, float]:
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),  # sensitivity: share of sick patients caught
        "specificity": recall_score(y, pred, pos_label=0),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
    }


def youden_threshold(y, proba) -> float:
    fpr, tpr, thr = roc_curve(y, proba)
    j = tpr - fpr
    best = int(np.argmax(j))
    return float(np.clip(thr[best], 0.05, 0.95))


def oof_proba(pipe, X, y, cv) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        return cross_val_predict(clone(pipe), X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]


def run_dataset(name: str, model_names: list[str], ensemble: bool = True) -> list[dict]:
    ds = datasets.load(name)
    print(f"\n{'=' * 78}\n{ds.title}: {len(ds.X)} patients, {len(ds.features)} features, "
          f"{ds.y.mean():.1%} positive ({ds.target_names[1]})\n{'=' * 78}")

    X_all, y_all = ds.X[ds.features], ds.y
    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=0.2, stratify=y_all, random_state=SEED
    )
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    zoo = model_zoo(pos_weight)

    rows, fitted, oof = [], {}, {}

    def record(model_name, pipe, cv_auc, best_params, elapsed):
        proba = pipe.predict_proba(X_test)[:, 1]
        test = metrics_at(y_test, proba, 0.5)
        rows.append({"dataset": name, "model": model_name, "cv_roc_auc": cv_auc,
                     **{f"test_{k}": v for k, v in test.items()},
                     "fit_seconds": round(elapsed, 1), "best_params": best_params})
        fitted[model_name] = pipe
        print(f"  {model_name:<20} CV AUC {cv_auc:.3f} | test AUC {test['roc_auc']:.3f} "
              f"acc {test['accuracy']:.3f} recall {test['recall']:.3f} f1 {test['f1']:.3f} "
              f"({elapsed:.1f}s)")

    for model_name in model_names:
        estimator, grid = zoo[model_name]
        pipe = Pipeline([("prep", make_preprocessor(ds.numeric, ds.categorical)),
                         ("clf", estimator)])
        search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=-1)
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            search.fit(X_train, y_train)
        params = {k.removeprefix("clf__").removeprefix("estimator__"): v
                  for k, v in search.best_params_.items()}
        record(model_name, search.best_estimator_, search.best_score_, params,
               time.perf_counter() - t0)

    if ensemble and len(model_names) > 1:
        t0 = time.perf_counter()
        vote = VotingClassifier([(n, clone(fitted[n])) for n in model_names], voting="soft")
        oof["ensemble"] = oof_proba(vote, X_train, y_train, cv)
        cv_auc = roc_auc_score(y_train, oof["ensemble"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            vote.fit(X_train, y_train)
        record("ensemble", vote, cv_auc, {"members": model_names}, time.perf_counter() - t0)

    best = max(rows, key=lambda r: r["cv_roc_auc"])
    # Near-tie: averaging four models has lower variance than any one, so prefer it.
    ens = next((r for r in rows if r["model"] == "ensemble"), None)
    if ens and ens["cv_roc_auc"] >= best["cv_roc_auc"] - 0.002:
        best = ens
    best_name = best["model"]
    best_pipe = fitted[best_name]
    if best_name not in oof:
        oof[best_name] = oof_proba(best_pipe, X_train, y_train, cv)
    threshold = youden_threshold(y_train, oof[best_name])
    tuned = metrics_at(y_test, best_pipe.predict_proba(X_test)[:, 1], threshold)
    best.update({f"tuned_{k}": v for k, v in tuned.items()}, threshold=threshold)
    print(f"  -> best by CV AUC: {best_name}; tuned threshold {threshold:.2f} -> test "
          f"acc {tuned['accuracy']:.3f} recall {tuned['recall']:.3f} "
          f"specificity {tuned['specificity']:.3f} f1 {tuned['f1']:.3f}")

    save_plots(ds, fitted, best_name, X_test, y_test, threshold)

    # Deploy: same configuration, refit on every patient.
    final = clone(best_pipe)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        final.fit(X_all, y_all)

    MODELS_DIR.mkdir(exist_ok=True)
    stats = {}
    for f in ds.features:
        col = X_all[f].dropna()
        stats[f] = {"min": float(col.min()), "max": float(col.max()),
                    "p05": float(col.quantile(0.05)), "p95": float(col.quantile(0.95)),
                    "median": float(col.median()), "mode": float(col.mode().iloc[0])}
    joblib.dump({
        "pipeline": final,
        "model_name": best_name,
        "dataset": ds.name,
        "title": ds.title,
        "features": ds.features,
        "numeric": ds.numeric,
        "categorical": ds.categorical,
        "descriptions": ds.descriptions,
        "target_names": ds.target_names,
        "feature_medians": {f: s["median"] for f, s in stats.items()},
        "feature_stats": stats,
        "threshold": threshold,
        "n_patients": int(len(X_all)),
        "prevalence": float(y_all.mean()),
        "metrics": {k: v for k, v in best.items() if k not in ("dataset", "model")},
    }, MODELS_DIR / f"{ds.name}.joblib")
    return rows


def save_plots(ds, fitted: dict, best_name: str, X_test, y_test, threshold: float) -> None:
    out = OUT_DIR / ds.name
    out.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    for model_name, pipe in fitted.items():
        RocCurveDisplay.from_estimator(pipe, X_test, y_test, name=model_name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="chance")
    ax.set_title(f"ROC curves (test set): {ds.title}", fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "roc_curves.png", dpi=130)
    plt.close(fig)

    best_pipe = fitted[best_name]
    pred = (best_pipe.predict_proba(X_test)[:, 1] >= threshold).astype(int)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=list(ds.target_names),
                                            cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"{best_name} @ threshold {threshold:.2f}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=130)
    plt.close(fig)

    imp = permutation_importance(best_pipe, X_test, y_test, scoring="roc_auc",
                                 n_repeats=20, random_state=SEED, n_jobs=-1)
    order = np.argsort(imp.importances_mean)[-15:]
    fig, ax = plt.subplots(figsize=(6, 0.35 * len(order) + 1.2))
    ax.barh(np.array(X_test.columns)[order], imp.importances_mean[order],
            xerr=imp.importances_std[order], color="#4C72B0")
    ax.set_xlabel("Drop in test ROC-AUC when feature is shuffled")
    ax.set_title(f"{best_name}: feature importance", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "feature_importance.png", dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=list(datasets.LOADERS),
                        choices=list(datasets.LOADERS))
    parser.add_argument("--models", nargs="+", default=list(model_zoo(1.0)),
                        choices=list(model_zoo(1.0)))
    parser.add_argument("--no-ensemble", action="store_true")
    args = parser.parse_args()

    rows = []
    for name in args.datasets:
        rows.extend(run_dataset(name, args.models, ensemble=not args.no_ensemble))

    OUT_DIR.mkdir(exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(OUT_DIR / "results.csv", index=False)
    (OUT_DIR / "results.json").write_text(json.dumps(rows, indent=2, default=str))

    cols = ["dataset", "model", "cv_roc_auc", "test_roc_auc", "test_accuracy",
            "test_recall", "test_specificity", "test_f1"]
    table = results[cols].round(3)
    print("\nSummary (threshold 0.5)\n" + table.to_string(index=False))
    tuned = results.dropna(subset=["threshold"])[
        ["dataset", "model", "threshold", "tuned_accuracy", "tuned_recall",
         "tuned_specificity", "tuned_f1"]].round(3)
    print("\nSaved models at their tuned threshold\n" + tuned.to_string(index=False))
    (OUT_DIR / "results.md").write_text(table.to_string(index=False) + "\n\n"
                                        + tuned.to_string(index=False))
    print(f"\nModels saved to {MODELS_DIR}\nResults and plots saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
