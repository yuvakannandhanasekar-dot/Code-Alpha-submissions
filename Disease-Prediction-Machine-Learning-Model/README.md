# Disease Prediction from Structured Medical Data

Predicts the probability that a patient has a disease from tabular clinical data
(symptoms, age, blood-test and lab results) using four classifiers: **Logistic
Regression, SVM, Random Forest and XGBoost**, plus a soft-voting ensemble of all four. They
are trained and compared on three UCI datasets; the best model for each is saved and served
through **Prognos**, an interactive web interface that can also read lab reports and
doctor's prescriptions.

| Dataset | Patients | Features | Positive class | Source |
|---|---|---|---|---|
| Heart Disease (Cleveland) | 303 | 13: age, sex, chest-pain type, blood pressure, cholesterol, fasting blood sugar, ECG, max heart rate, exercise angina, ST depression, vessels, thallium test | heart disease (`num > 0`) | UCI, downloaded on first run |
| Diabetes (Pima Indians) | 768 | 8: pregnancies, glucose, blood pressure, skin fold, insulin, BMI, pedigree, age | diabetes | originally UCI; fetched from a public mirror because UCI no longer hosts it |
| Breast Cancer Wisconsin (Diagnostic) | 569 | 30 cell-nucleus measurements from a biopsy image | malignant | UCI, bundled with scikit-learn |

## Quick start

Double-click **`start.bat`** (Windows), or:

```powershell
pip install -r requirements.txt
python app.py --open
```

The app opens at http://127.0.0.1:5050. If models are missing (fresh checkout), they are
trained automatically on first start (about a minute). It runs on the production WSGI
server `waitress`; `--dev` uses Flask's auto-reloading server instead, and `--host 0.0.0.0`
makes it reachable from other devices on your network. Everything runs locally: imported
reports are read in memory and never stored or sent anywhere.

## Pipeline

```
raw CSV ─► clean (heart "?" → NaN, num>0 → 1; Pima zeros in glucose/BP/skin/insulin/BMI → NaN)
        ─► stratified 80/20 train/test split
        ─► Pipeline[ numeric: median impute + standardise | categorical: mode impute + one-hot ]
                   ─► LR | calibrated SVM | Random Forest | XGBoost
        ─► GridSearchCV, 5-fold stratified, ROC-AUC (training set only)
        ─► soft-voting ensemble of the four tuned models
        ─► best of five by CV ROC-AUC (ensemble wins near-ties)
        ─► decision threshold tuned on out-of-fold predictions (Youden's J)
        ─► evaluate on held-out test set
        ─► refit on all patients ─► models/<dataset>.joblib
```

- Imputation and scaling sit inside the pipeline, so they are fitted on training folds only.
- Class imbalance: `class_weight="balanced"` (LR, SVM, RF) and `scale_pos_weight` (XGBoost).
- SVM scores are Platt-calibrated, so every model outputs a usable probability.
- Model choice and threshold both come from cross-validation on the training set; the test
  set is only used to report. The deployed model is then refit on all patients (25 % more data).
- Reported metrics: accuracy, precision, recall (sensitivity), specificity, F1, ROC-AUC.

| File | Purpose |
|---|---|
| `datasets.py` | Download, cache and clean each dataset; feature metadata and descriptions |
| `models.py` | Preprocessing and the four classifiers with their search grids |
| `train.py` | Tune, evaluate, compare, save best models, plots and results tables |
| `predict.py` | Command-line prediction for new patients |
| `service.py` | Prediction engine: probability, explanations, what-if, sensitivity curves |
| `clinical.py` | Field labels, units, input types and clinical reference ranges |
| `report_parser.py` | Reads PDFs / photos / text, extracts lab values and medicines |
| `app.py` + `web/` | Prognos web interface (Flask + waitress) |
| `start.bat` | One-click launcher: installs requirements, starts the app, opens the browser |
| `tests/` | pytest suite for parser, engine and API |
| `examples/` | Sample patient files for `predict.py` |

## Setup

```powershell
pip install -r requirements.txt
```

## Train

```powershell
python train.py
```

Options: `--datasets heart diabetes breast_cancer` and `--models logistic_regression svm random_forest xgboost`.
Takes about a minute or two on a laptop. Writes:

- `models/<dataset>.joblib`: best pipeline plus feature metadata and metrics
- `outputs/results.csv|json|md`: every model × dataset
- `outputs/<dataset>/roc_curves.png`, `confusion_matrix.png`, `feature_importance.png`

## Web interface: Prognos

**Left: the requisition.** One tab per disease, each with a live risk ring, so values you enter
or import are screened against every model at once (age is shared).
- Number box plus a slider whose track is coloured by clinical reference bands (e.g. BP normal /
  elevated / stage 1 / stage 2). The cohort's middle-90 % range is shaded, and a flag appears
  when a value is out of range.
- Blank values are filled with the cohort's typical value, shown faintly as `≈ value`.
- **Enter** jumps to the next field. Example patients (typical healthy / typical diseased) are
  one click away.

**Right: the readout.**
- **Risk dial** with the model's tuned cut-off, an animated percentage and a **Pin baseline**
  ghost needle to compare changes.
- **Risk trail.** Every change adds a point; click one to go back to it, or press
  **Ctrl+Z / Ctrl+Shift+Z** to undo and redo.
- **Why:** how far each entered value moves the risk compared with a typical patient. Hovering a
  driver highlights its field (and the other way round); clicking it jumps there.
- **What if:** the risk if blood pressure, cholesterol, glucose or BMI were brought into range;
  **Try it** applies the change. A curve shows the risk across one value's whole range: hover to
  read it, click to set it.
- **Context:** medicines and diagnoses from an imported prescription, with how each one
  distorts the model's inputs.
- **Model:** accuracy figures and saved history (stored in this browser only).
- Light / dark / auto theme toggle and a print-friendly one-page summary.

**Import a lab report or prescription.** Drop a PDF, a photo or scan (offline OCR), or paste
text. The parser finds age, sex, BP, glucose (fasting vs. 2-h, mmol/L converted), cholesterol
(total, not HDL/LDL), insulin, BMI (or weight + height), HbA1c, treadmill/ECG findings,
chest-pain type and more. Each value is shown with the line it came from for you to approve.

**Prescription awareness.** Medicines are recognised (metformin, statins, beta-blockers, ACE
inhibitors/ARBs, nitrates, antiplatelets, steroids, tamoxifen/letrozole…) and each comes with a
note on how it distorts the model's inputs. A statin lowers measured cholesterol, a beta-blocker
blunts max heart rate, steroids raise glucose. The models were trained on untreated
measurements, so these notes are shown beside the result rather than silently changing it.

### HTTP API

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/api/health` | | status, version, loaded models |
| GET | `/api/meta` | | fields, reference ranges, presets, metrics per model |
| POST | `/api/predict` | `{"dataset": "heart", "values": {"age": 60, ...}}` | probability, band, decision, contributions, what-ifs, flags |
| POST | `/api/screen` | `{"heart": {...}, "diabetes": {...}, "breast_cancer": {...}}` | `predict` result for each model |
| POST | `/api/sweep` | `{"dataset", "values", "feature"}` | risk across that feature's range |
| POST | `/api/parse` | multipart `file`, or `{"text": "..."}` | extracted values, medications, diagnoses |

Bad input returns HTTP 400 with `{"error": "..."}`.

## Tests

```powershell
python -m pytest
```

27 tests cover the report parser (unit conversion, HDL vs. total cholesterol, insulin the drug vs.
the lab value, PDF and OCR input), the prediction engine (healthy < diseased ordering, imputation,
what-ifs, sensitivity curves) and every API route, including error handling.

## Command-line prediction

```powershell
python predict.py heart age=63 sex=1 cp=4 trestbps=145 chol=233 thalach=150 exang=1 oldpeak=2.3
python predict.py heart --json examples/heart_patients.json
python predict.py diabetes --csv examples/diabetes_patients.csv
python predict.py diabetes --interactive
python predict.py breast_cancer --features
```

Features you leave out are imputed with the training median (numeric) or mode
(categorical), and the output lists which ones were imputed. Each patient gets
P(disease) and a risk band: LOW < 20 % ≤ MODERATE < 50 % ≤ HIGH < 80 % ≤ VERY HIGH.
The yes/no label uses the model's tuned cut-off; `--threshold` overrides it.

## Results

Held-out test set (20 %), threshold 0.5. **Bold** = model saved for prediction.

| Dataset | Model | CV AUC | Test AUC | Accuracy | Recall | Specificity | F1 |
|---|---|---|---|---|---|---|---|
| Heart | **Logistic Regression** | 0.910 | 0.961 | 0.869 | 0.929 | 0.818 | 0.867 |
| Heart | SVM | 0.903 | 0.951 | 0.852 | 0.929 | 0.788 | 0.852 |
| Heart | Random Forest | 0.903 | 0.947 | 0.869 | 0.929 | 0.818 | 0.867 |
| Heart | XGBoost | 0.886 | 0.963 | 0.918 | 0.964 | 0.879 | 0.915 |
| Heart | Ensemble | 0.903 | 0.959 | 0.869 | 0.929 | 0.818 | 0.867 |
| Diabetes | Logistic Regression | 0.845 | 0.810 | 0.708 | 0.667 | 0.730 | 0.615 |
| Diabetes | SVM | 0.849 | 0.810 | 0.708 | 0.500 | 0.820 | 0.545 |
| Diabetes | Random Forest | 0.842 | 0.821 | 0.753 | 0.778 | 0.740 | 0.689 |
| Diabetes | XGBoost | 0.841 | 0.820 | 0.747 | 0.778 | 0.730 | 0.683 |
| Diabetes | **Ensemble** | 0.849 | 0.817 | 0.740 | 0.704 | 0.760 | 0.655 |
| Breast cancer | Logistic Regression | 0.995 | 0.996 | 0.974 | 0.952 | 0.986 | 0.964 |
| Breast cancer | SVM | 0.996 | 0.997 | 0.982 | 0.952 | 1.000 | 0.976 |
| Breast cancer | Random Forest | 0.990 | 0.998 | 0.974 | 0.929 | 1.000 | 0.963 |
| Breast cancer | XGBoost | 0.995 | 0.992 | 0.974 | 0.929 | 1.000 | 0.963 |
| Breast cancer | **Ensemble** | 0.996 | 0.997 | 0.991 | 0.976 | 1.000 | 0.988 |

Saved models at their tuned cut-off, compared with the first version (single best model, cut-off 0.5):

| Dataset | Saved model | Cut-off | Accuracy | Recall | Specificity | F1 | First version (acc / recall / F1) |
|---|---|---|---|---|---|---|---|
| Heart | Logistic Regression | 0.55 | 0.885 | 0.929 | 0.848 | 0.881 | 0.869 / 0.929 / 0.867 |
| Diabetes | Ensemble | 0.40 | 0.727 | 0.815 | 0.680 | 0.677 | 0.708 / 0.500 / 0.545 |
| Breast cancer | Ensemble | 0.50 | 0.991 | 0.976 | 1.000 | 0.988 | 0.982 / 0.952 / 0.976 |

Observations:
- The biggest gain is diabetes screening: the ensemble with a tuned cut-off catches 82 % of
  diabetic patients instead of 50 %, for a small loss in specificity.
- All algorithms score within a few AUC points of each other. The test sets (61–154 patients)
  are too small to separate them reliably: one patient is 0.7–1.6 accuracy points.
- Breast cancer is close to separable from the nucleus measurements (AUC ≈ 0.99).
- Diabetes is the hardest. Glucose is by far the strongest predictor, then BMI, pregnancies
  and family history (`outputs/diabetes/feature_importance.png`).

## Limitations

These are small, old, single-site public datasets. The models are for learning and
comparison, not clinical use: they have not been validated on other populations, and
a probability from them is not a diagnosis.
