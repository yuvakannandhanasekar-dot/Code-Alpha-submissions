"""Preprocessing and the four classifiers with their hyper-parameter search spaces."""
from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

SEED = 42


def make_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """Median-impute + standardise numeric columns; mode-impute + one-hot categoricals."""
    transformers = [
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
    ]
    if categorical:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical))
    return ColumnTransformer(transformers)


def model_zoo(pos_weight: float) -> dict[str, tuple[object, dict]]:
    """Return {name: (estimator, param_grid)}. Grid keys are prefixed for the Pipeline."""
    return {
        "logistic_regression": (
            LogisticRegression(max_iter=5000, class_weight="balanced", random_state=SEED),
            {
                "clf__C": [0.01, 0.1, 1, 10],
                "clf__l1_ratio": [0.0, 1.0],  # 0 = L2 (ridge), 1 = L1 (lasso)
                "clf__solver": ["saga"],
            },
        ),
        # SVMs output margins, not probabilities: Platt-calibrate them (sigmoid) via
        # internal CV so predict_proba gives a usable disease probability.
        "svm": (
            CalibratedClassifierCV(
                SVC(class_weight="balanced", random_state=SEED),
                method="sigmoid", cv=5, ensemble=False,
            ),
            {
                "clf__estimator__kernel": ["rbf", "linear"],
                "clf__estimator__C": [0.1, 1, 10],
                "clf__estimator__gamma": ["scale", 0.01, 0.1],
            },
        ),
        "random_forest": (
            RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1),
            {
                "clf__n_estimators": [200, 500],
                "clf__max_depth": [None, 5, 10],
                "clf__min_samples_leaf": [1, 3, 5],
                "clf__max_features": ["sqrt", 0.5],
            },
        ),
        "xgboost": (
            XGBClassifier(
                eval_metric="logloss",
                scale_pos_weight=pos_weight,
                random_state=SEED,
                n_jobs=-1,
            ),
            {
                "clf__n_estimators": [200, 400],
                "clf__max_depth": [2, 3, 5],
                "clf__learning_rate": [0.03, 0.1],
                "clf__subsample": [0.8, 1.0],
                "clf__colsample_bytree": [0.7, 1.0],
            },
        ),
    }
