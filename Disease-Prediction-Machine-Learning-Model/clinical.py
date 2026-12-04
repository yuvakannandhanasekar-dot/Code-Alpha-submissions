"""Clinical metadata for the interface: labels, units, input types, groups and
reference bands used to flag each value as normal / borderline / abnormal.

Reference bands are standard adult cut-offs (AHA/ACC, ADA, WHO). They are shown to
the user as context; the models learn their own relationships from the data.
"""
from __future__ import annotations

OK, WARN, BAD = "ok", "warn", "bad"


def bands(*spec):
    """bands((120, "normal", OK), (130, "elevated", WARN), (None, "high", BAD))."""
    return [{"upTo": u, "label": l, "tone": t} for u, l, t in spec]


HEART = {
    "age": dict(label="Age", unit="years", group="Patient", kind="number", step=1, min=18, max=100),
    "sex": dict(label="Sex", group="Patient", kind="select",
                options=[(1, "Male"), (0, "Female")]),
    "cp": dict(label="Chest pain type", group="Symptoms", kind="select",
               options=[(1, "Typical angina"), (2, "Atypical angina"),
                        (3, "Non-anginal pain"), (4, "Asymptomatic")],
               help="Asymptomatic patients in this cohort were often referred for silent ischaemia."),
    "exang": dict(label="Exercise-induced angina", group="Symptoms", kind="select",
                  options=[(0, "No"), (1, "Yes")]),
    "trestbps": dict(label="Resting systolic BP", unit="mm Hg", group="Vitals", kind="number",
                     step=1, min=80, max=220,
                     bands=bands((120, "normal", OK), (130, "elevated", WARN),
                                 (140, "stage 1 HTN", WARN), (None, "stage 2 HTN", BAD))),
    "chol": dict(label="Serum cholesterol", unit="mg/dL", group="Blood tests", kind="number",
                 step=1, min=100, max=600,
                 bands=bands((200, "desirable", OK), (240, "borderline", WARN), (None, "high", BAD))),
    "fbs": dict(label="Fasting blood sugar > 120 mg/dL", group="Blood tests", kind="select",
                options=[(0, "No"), (1, "Yes")]),
    "restecg": dict(label="Resting ECG", group="ECG & stress test", kind="select",
                    options=[(0, "Normal"), (1, "ST-T wave abnormality"),
                             (2, "Left ventricular hypertrophy")]),
    "thalach": dict(label="Max heart rate achieved", unit="bpm", group="ECG & stress test",
                    kind="number", step=1, min=60, max=220,
                    help="Lower than expected for age (≈ 220 − age) suggests poor exercise tolerance."),
    "oldpeak": dict(label="ST depression (exercise)", unit="mm", group="ECG & stress test",
                    kind="number", step=0.1, min=0, max=7,
                    bands=bands((1, "normal", OK), (2, "borderline", WARN), (None, "significant", BAD))),
    "slope": dict(label="Peak exercise ST slope", group="ECG & stress test", kind="select",
                  options=[(1, "Upsloping"), (2, "Flat"), (3, "Downsloping")]),
    "ca": dict(label="Major vessels on fluoroscopy", group="Imaging", kind="select",
               options=[(0, "0"), (1, "1"), (2, "2"), (3, "3")]),
    "thal": dict(label="Thallium stress test", group="Imaging", kind="select",
                 options=[(3, "Normal"), (6, "Fixed defect"), (7, "Reversible defect")]),
}

DIABETES = {
    "age": dict(label="Age", unit="years", group="Patient", kind="number", step=1, min=21, max=90),
    "pregnancies": dict(label="Pregnancies", group="Patient", kind="number", step=1, min=0, max=17),
    "diabetes_pedigree": dict(label="Family history score", unit="DPF", group="Patient",
                              kind="number", step=0.01, min=0.05, max=2.5,
                              help="Diabetes pedigree function: higher = more diabetic relatives, more closely related."),
    "glucose": dict(label="2-h glucose (OGTT)", unit="mg/dL", group="Blood tests", kind="number",
                    step=1, min=40, max=250,
                    bands=bands((140, "normal", OK), (200, "prediabetes", WARN), (None, "diabetic range", BAD))),
    "insulin": dict(label="2-h serum insulin", unit="µU/mL", group="Blood tests", kind="number",
                    step=1, min=10, max=850,
                    bands=bands((16, "low", WARN), (166, "normal", OK), (None, "high", WARN))),
    "blood_pressure": dict(label="Diastolic BP", unit="mm Hg", group="Vitals", kind="number",
                           step=1, min=30, max=130,
                           bands=bands((80, "normal", OK), (90, "stage 1 HTN", WARN), (None, "stage 2 HTN", BAD))),
    "bmi": dict(label="BMI", unit="kg/m²", group="Vitals", kind="number", step=0.1, min=15, max=67,
                bands=bands((18.5, "underweight", WARN), (25, "healthy", OK), (30, "overweight", WARN),
                            (None, "obese", BAD))),
    "skin_thickness": dict(label="Triceps skin fold", unit="mm", group="Vitals", kind="number",
                           step=1, min=5, max=100),
}

# Values a clinician can realistically move, and the target used for "what if" hints.
MODIFIABLE = {
    "heart": {"trestbps": 120, "chol": 199},
    "diabetes": {"glucose": 139, "bmi": 24.9, "blood_pressure": 79},
    "breast_cancer": {},
}

NOTES = {
    "heart": "Trained on 303 patients referred for angiography (Cleveland Clinic). "
             "Positive = > 50 % narrowing of a major coronary vessel.",
    "diabetes": "Trained on 768 Pima Indian women aged 21+. Predictions for men or other "
                "populations are extrapolation.",
    "breast_cancer": "Trained on 569 fine-needle aspirate biopsies. Inputs are measurements of "
                     "cell nuclei from the digitised biopsy image.",
}


def _breast_fields(features: list[str]) -> dict:
    groups = {"mean": "Mean of nuclei", "se": "Standard error", "worst": "Worst (largest 3)"}
    units: dict[str, str] = {}  # image-derived measurements, unitless in the dataset
    out = {}
    for f in features:
        if f.startswith("mean_"):
            g, base = "mean", f[5:]
        elif f.startswith("worst_"):
            g, base = "worst", f[6:]
        else:
            g, base = "se", f.removesuffix("_error")
        out[f] = dict(label=base.replace("_", " ").capitalize(), group=groups[g],
                      unit=units.get(base, ""), kind="number")
    return out


def field_spec(bundle: dict) -> list[dict]:
    """Merge clinical metadata with the dataset statistics stored in the model bundle."""
    name = bundle["dataset"]
    meta = {"heart": HEART, "diabetes": DIABETES}.get(name) or _breast_fields(bundle["features"])
    stats = bundle.get("feature_stats", {})
    fields = []
    for f in bundle["features"]:
        m = dict(meta.get(f, {"label": f, "kind": "number", "group": "Other"}))
        s = stats.get(f, {})
        if m["kind"] == "number":
            lo, hi = m.get("min", s.get("min", 0)), m.get("max", s.get("max", 1))
            span = hi - lo
            m.setdefault("step", 1 if span > 50 else 0.1 if span > 2 else 0.001)
            m["min"], m["max"] = lo, hi
        if "options" in m:
            m["options"] = [{"value": v, "label": l} for v, l in m["options"]]
        m.update(key=f, description=bundle["descriptions"].get(f, ""),
                 default=s.get("mode") if m["kind"] == "select" else s.get("median"),
                 typical=[s.get("p05"), s.get("p95")])
        fields.append(m)
    return fields
