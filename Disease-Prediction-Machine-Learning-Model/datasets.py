"""Loaders for the three UCI medical datasets.

Each loader returns a ``Dataset`` with a feature DataFrame, a binary target
(1 = disease present), and the column metadata the pipeline needs to build its
preprocessing (which columns are numeric, which are categorical) and the
prediction CLI needs to prompt for input.

Raw files are downloaded once and cached under ``data/``.
"""
from __future__ import annotations

import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"


@dataclass
class Dataset:
    name: str
    title: str
    X: pd.DataFrame
    y: pd.Series
    numeric: list[str]
    categorical: list[str]
    target_names: tuple[str, str]
    descriptions: dict[str, str] = field(default_factory=dict)

    @property
    def features(self) -> list[str]:
        return self.numeric + self.categorical


def _download(url: str, filename: str) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / filename
    if not path.exists():
        print(f"Downloading {url} -> {path}")
        req = urllib.request.Request(url, headers={"User-Agent": "disease-prediction/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            path.write_bytes(resp.read())
    return path


# --------------------------------------------------------------------------- #
# Heart disease (UCI, Cleveland subset: 303 patients, 13 attributes)
# --------------------------------------------------------------------------- #
HEART_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)
HEART_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]
HEART_DESC = {
    "age": "Age in years",
    "sex": "Sex (1 = male, 0 = female)",
    "cp": "Chest pain type (1 typical angina, 2 atypical angina, 3 non-anginal, 4 asymptomatic)",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Serum cholesterol (mg/dl)",
    "fbs": "Fasting blood sugar > 120 mg/dl (1 = yes, 0 = no)",
    "restecg": "Resting ECG (0 normal, 1 ST-T abnormality, 2 LV hypertrophy)",
    "thalach": "Maximum heart rate achieved",
    "exang": "Exercise-induced angina (1 = yes, 0 = no)",
    "oldpeak": "ST depression induced by exercise relative to rest",
    "slope": "Slope of peak exercise ST segment (1 up, 2 flat, 3 down)",
    "ca": "Number of major vessels coloured by fluoroscopy (0-3)",
    "thal": "Thallium stress test (3 normal, 6 fixed defect, 7 reversible defect)",
}


def load_heart() -> Dataset:
    path = _download(HEART_URL, "processed.cleveland.data")
    df = pd.read_csv(path, header=None, names=HEART_COLUMNS, na_values="?")
    y = (df.pop("num") > 0).astype(int)  # 0 = no disease, 1-4 = disease
    return Dataset(
        name="heart",
        title="Heart Disease (UCI Cleveland)",
        X=df,
        y=y.rename("target"),
        numeric=["age", "trestbps", "chol", "thalach", "oldpeak", "ca", "sex", "fbs", "exang"],
        categorical=["cp", "restecg", "slope", "thal"],
        target_names=("no heart disease", "heart disease"),
        descriptions=HEART_DESC,
    )


# --------------------------------------------------------------------------- #
# Diabetes (Pima Indians Diabetes, originally from the UCI repository:
# 768 women, 8 attributes). UCI no longer hosts the file, so it is fetched
# from a widely used mirror of the original.
# --------------------------------------------------------------------------- #
DIABETES_URL = (
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
    "pima-indians-diabetes.data.csv"
)
DIABETES_COLUMNS = [
    "pregnancies", "glucose", "blood_pressure", "skin_thickness",
    "insulin", "bmi", "diabetes_pedigree", "age", "outcome",
]
DIABETES_DESC = {
    "pregnancies": "Number of times pregnant",
    "glucose": "Plasma glucose, 2 h oral glucose tolerance test (mg/dl)",
    "blood_pressure": "Diastolic blood pressure (mm Hg)",
    "skin_thickness": "Triceps skin-fold thickness (mm)",
    "insulin": "2-hour serum insulin (mu U/ml)",
    "bmi": "Body mass index (kg/m^2)",
    "diabetes_pedigree": "Diabetes pedigree function (family history score)",
    "age": "Age in years",
}
# In this dataset a 0 in these columns means "not measured", not a real value.
DIABETES_ZERO_IS_MISSING = ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]


def load_diabetes() -> Dataset:
    path = _download(DIABETES_URL, "pima-indians-diabetes.data.csv")
    df = pd.read_csv(path, header=None, names=DIABETES_COLUMNS)
    df[DIABETES_ZERO_IS_MISSING] = df[DIABETES_ZERO_IS_MISSING].replace(0, np.nan)
    y = df.pop("outcome").astype(int)
    return Dataset(
        name="diabetes",
        title="Diabetes (Pima Indians, UCI)",
        X=df,
        y=y.rename("target"),
        numeric=list(df.columns),
        categorical=[],
        target_names=("no diabetes", "diabetes"),
        descriptions=DIABETES_DESC,
    )


# --------------------------------------------------------------------------- #
# Breast cancer (UCI Breast Cancer Wisconsin Diagnostic: 569 biopsies,
# 30 cell-nucleus measurements). Ships with scikit-learn.
# --------------------------------------------------------------------------- #
def load_breast_cancer() -> Dataset:
    from sklearn.datasets import load_breast_cancer as _sk_load

    raw = _sk_load(as_frame=True)
    X = raw.data.copy()
    X.columns = [c.replace(" ", "_") for c in X.columns]
    # scikit-learn codes malignant = 0, benign = 1; flip so 1 = disease (malignant).
    y = (raw.target == 0).astype(int).rename("target")
    desc = {c: c.replace("_", " ").capitalize() + " of the cell nuclei" for c in X.columns}
    return Dataset(
        name="breast_cancer",
        title="Breast Cancer Wisconsin Diagnostic (UCI)",
        X=X,
        y=y,
        numeric=list(X.columns),
        categorical=[],
        target_names=("benign", "malignant"),
        descriptions=desc,
    )


LOADERS = {
    "heart": load_heart,
    "diabetes": load_diabetes,
    "breast_cancer": load_breast_cancer,
}


def load(name: str) -> Dataset:
    try:
        return LOADERS[name]()
    except KeyError:
        raise ValueError(f"Unknown dataset {name!r}; choose from {list(LOADERS)}") from None
