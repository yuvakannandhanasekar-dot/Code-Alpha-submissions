"""Read a lab report or doctor's prescription (PDF, image, or text) and pull out
model inputs, medications and diagnoses.

* Text comes from pypdf (PDF), RapidOCR (images, offline), or the upload itself.
* Lab values are matched with label patterns and converted to the model's units
  (e.g. glucose mmol/L -> mg/dL). Every match keeps the line it came from, so the
  user can check it before it is applied.
* Medications are recognised from a drug list. Each drug class carries notes on how
  treatment distorts the measurements the models see (a statin lowers cholesterol,
  a beta-blocker lowers max heart rate, ...). The models were trained on untreated
  measurements and know nothing about medication, so these notes are shown next to
  the result; they never silently change the probability.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

NUM = r"(\d{1,4}(?:\.\d+)?)"
GAP = r"[^\d\n]{0,32}?"  # label ... value on the same line


@dataclass
class Found:
    dataset: str
    feature: str
    value: float
    snippet: str
    note: str = ""


@dataclass
class ParseResult:
    source: str
    text: str
    fields: list[Found] = field(default_factory=list)
    medications: list[dict] = field(default_factory=list)
    conditions: list[str] = field(default_factory=list)
    context: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "text": self.text[:6000],
            "fields": [f.__dict__ for f in self.fields],
            "medications": self.medications,
            "conditions": self.conditions,
            "context": self.context,
        }


# --------------------------------------------------------------------------- #
# Text extraction
# --------------------------------------------------------------------------- #
_ocr = None


def _ocr_image(data: bytes) -> str:
    global _ocr
    import numpy as np
    from PIL import Image

    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr = RapidOCR()
    img = Image.open(io.BytesIO(data)).convert("RGB")
    if max(img.size) > 2400:
        img.thumbnail((2400, 2400))
    result, _ = _ocr(np.array(img))
    if not result:
        return ""
    # Group boxes into lines by vertical centre so "Glucose ..... 148" stays together.
    items = sorted(((sum(p[1] for p in box) / 4, box[0][0], text, abs(box[2][1] - box[0][1]))
                    for box, text, _ in result))
    lines, current, last_y = [], [], None
    for y, x, text, h in items:
        if last_y is not None and abs(y - last_y) > max(h, 10) * 0.6:
            lines.append(" ".join(t for _, t in sorted(current)))
            current = []
        current.append((x, text))
        last_y = y
    if current:
        lines.append(" ".join(t for _, t in sorted(current)))
    return "\n".join(lines)


def extract_text(filename: str, data: bytes) -> tuple[str, str]:
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        if text.strip():
            return text, "pdf"
        raise ValueError("This PDF has no text layer (it is a scan). Upload it as an image instead.")
    if name.endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")):
        return _ocr_image(data), "ocr"
    return data.decode("utf-8", errors="replace"), "text"


# --------------------------------------------------------------------------- #
# Lab values
# --------------------------------------------------------------------------- #
def _num(m, i=1) -> float:
    return float(m.group(i))


def _line_of(text: str, pos: int) -> str:
    start = text.rfind("\n", 0, pos) + 1
    end = text.find("\n", pos)
    return text[start:end if end != -1 else None].strip()[:160]


def _glucose_mgdl(value: float, line: str) -> tuple[float, str]:
    if "mmol" in line.lower() or value < 35:
        return round(value * 18.016), f"converted from {value} mmol/L"
    return value, ""


def _chol_mgdl(value: float, line: str) -> tuple[float, str]:
    if "mmol" in line.lower() or value < 20:
        return round(value * 38.67), f"converted from {value} mmol/L"
    return value, ""


def parse_labs(text: str, out: ParseResult) -> None:
    seen: set[tuple[str, str]] = set()

    def add(ds, feat, value, pos, note=""):
        if (ds, feat) in seen:
            return
        seen.add((ds, feat))
        out.fields.append(Found(ds, feat, float(value), _line_of(text, pos), note))

    def search(pattern, flags=re.I):
        return re.search(pattern, text, flags)

    # -- patient ------------------------------------------------------------
    if m := search(r"\bage\b\s*[:\-/]?\s*(\d{1,3})\b"):
        add("heart", "age", _num(m), m.start()); add("diabetes", "age", _num(m), m.start())
    elif m := search(r"\b(\d{1,3})\s*(?:y(?:ea)?rs?\b|yo\b|y/o\b|y\s*/\s*[mf]\b)"):
        add("heart", "age", _num(m), m.start()); add("diabetes", "age", _num(m), m.start())

    if m := search(r"\b(?:sex|gender)\b\s*[:\-]?\s*(male|female|m|f)\b"):
        add("heart", "sex", 1 if m.group(1).lower().startswith("m") else 0, m.start())
    elif m := search(r"\b\d{1,3}\s*(?:y(?:rs?)?)?\s*/\s*([mf])\b"):
        add("heart", "sex", 1 if m.group(1).lower() == "m" else 0, m.start())
    elif m := search(r"\b(Mrs|Ms|Miss)\b\.?", 0):
        add("heart", "sex", 0, m.start(), "inferred from title")
    elif m := search(r"\bMr\b\.?", 0):
        add("heart", "sex", 1, m.start(), "inferred from title")

    if m := search(r"\b(?:gravida|G)\s*[:\-]?\s*(\d{1,2})\s*P\s*\d|\bgravida\b\s*[:\-]?\s*(\d{1,2})"
                   r"|\bpregnancies\b" + GAP + NUM):
        val = next(g for g in m.groups() if g is not None)
        add("diabetes", "pregnancies", float(val), m.start())

    # -- vitals -------------------------------------------------------------
    if m := search(r"\b(?:b\.?\s?p\.?|blood pressure)\b" + GAP + r"(\d{2,3})\s*/\s*(\d{2,3})"):
        add("heart", "trestbps", _num(m, 1), m.start())
        add("diabetes", "blood_pressure", _num(m, 2), m.start())
    else:
        if m := search(r"\bsystolic\b" + GAP + NUM):
            add("heart", "trestbps", _num(m), m.start())
        if m := search(r"\bdiastolic\b" + GAP + NUM):
            add("diabetes", "blood_pressure", _num(m), m.start())

    if m := search(r"\bbmi\b" + GAP + NUM):
        add("diabetes", "bmi", _num(m), m.start())
    else:
        w = search(r"\bweight\b" + GAP + NUM + r"\s*kg")
        h = search(r"\bheight\b" + GAP + NUM + r"\s*(cm|m)\b")
        if w and h:
            hm = _num(h) / (100 if h.group(2).lower() == "cm" else 1)
            if 1.0 < hm < 2.3:
                add("diabetes", "bmi", round(_num(w) / hm ** 2, 1), w.start(),
                    f"calculated from weight {_num(w)} kg and height {hm:.2f} m")

    if m := search(r"\b(?:triceps|skin\s?fold|skin thickness)\b" + GAP + NUM):
        add("diabetes", "skin_thickness", _num(m), m.start())

    # -- blood tests ----------------------------------------------------------
    for m in re.finditer(r"^.*$", text, re.M):
        line = m.group(0)
        low = line.lower()
        if not re.search(r"glucose|sugar|\bfbs\b|\bfpg\b|\bppbs\b|\brbs\b|\bogtt\b|\bgtt\b", low):
            continue
        v = re.search(r"(?:glucose|sugar|fbs|fpg|ppbs|rbs|ogtt|gtt)\b" + GAP + NUM, low)
        if not v:
            continue
        value, note = _glucose_mgdl(float(v.group(1)), line)
        if re.search(r"fasting|\bfbs\b|\bfpg\b", low):
            add("heart", "fbs", 1 if value > 120 else 0, m.start(),
                f"fasting glucose {value:g} mg/dL {'>' if value > 120 else '≤'} 120 {note}".strip())
        elif re.search(r"2\s*-?\s*h|two.hour|post.?prandial|\bppbs\b|\bogtt\b|\bgtt\b|tolerance|after 75", low):
            add("diabetes", "glucose", value, m.start(), note)
        elif not re.search(r"urine", low):
            add("diabetes", "glucose", value, m.start(),
                ("random / unspecified glucose, used in place of 2-h OGTT. " + note).strip())

    for m in re.finditer(r"^.*$", text, re.M):
        line, low = m.group(0), m.group(0).lower()
        if "cholesterol" in low and not re.search(r"\b(hdl|ldl|vldl|non)\b", low):
            if v := re.search(r"cholesterol" + GAP + NUM, low):
                value, note = _chol_mgdl(float(v.group(1)), line)
                add("heart", "chol", value, m.start(), note)
                break

    if m := search(r"\binsulin\b(?!\s*(?:glargine|aspart|lispro|detemir|degludec|regular|human|inj))"
                   r"(?:[^\d\n]{0,12}\(?\s*(?:2|two)\s*-?\s*h(?:ou)?r?s?\.?\s*\)?)?"
                   + GAP + NUM + r"\s*(?:µ|u|mu|micro)"):
        add("diabetes", "insulin", _num(m), m.start())
    if m := search(r"\b(?:pedigree|dpf)\b" + GAP + NUM):
        add("diabetes", "diabetes_pedigree", _num(m), m.start())

    if m := search(r"\b(?:hba1c|a1c|glycated ha?emoglobin)\b" + GAP + NUM):
        v = _num(m)
        tone = "diabetic range (≥ 6.5 %)" if v >= 6.5 else "prediabetic (5.7–6.4 %)" if v >= 5.7 else "normal"
        out.context.append(f"HbA1c {v:g} % is {tone}. The diabetes model does not use HbA1c, "
                           "so weigh it alongside the prediction.")

    # -- cardiac work-up ------------------------------------------------------
    if m := search(r"\b(?:max(?:imum)?|peak|achieved)\b[^\n\d]{0,20}\b(?:heart rate|hr|pulse)\b"
                   + GAP + NUM + r"|\bthalach\b" + GAP + NUM):
        add("heart", "thalach", float(next(g for g in m.groups() if g)), m.start())
    if m := search(r"\b(?:st depression|st segment depression|oldpeak)\b" + GAP + NUM):
        add("heart", "oldpeak", _num(m), m.start())
    if m := search(r"\batypical angina\b"):
        add("heart", "cp", 2, m.start())
    elif m := search(r"\btypical angina\b|\bclassic(?:al)? angina\b"):
        add("heart", "cp", 1, m.start())
    elif m := search(r"\bnon[- ]?anginal\b"):
        add("heart", "cp", 3, m.start())
    elif m := search(r"\b(?:no chest pain|asymptomatic)\b"):
        add("heart", "cp", 4, m.start())
    if m := search(r"\bexercise[- ]induced angina\b\s*[:\-]?\s*(yes|no|present|absent|positive|negative)"):
        add("heart", "exang", 1 if m.group(1).lower() in ("yes", "present", "positive") else 0, m.start())
    if m := search(r"\b(?:left ventricular hypertrophy|lvh)\b"):
        add("heart", "restecg", 2, m.start())
    elif m := search(r"\bst[- ]?t (?:wave )?(?:abnormal|change)"):
        add("heart", "restecg", 1, m.start())
    elif m := search(r"\b(?:ecg|ekg)\b[^\n]{0,20}\b(?:normal|nad|wnl)\b"):
        add("heart", "restecg", 0, m.start())
    if m := search(r"\bdown[- ]?slop"):
        add("heart", "slope", 3, m.start())
    elif m := search(r"\bflat (?:st|slope)|\bslope\b[^\n]{0,10}\bflat\b"):
        add("heart", "slope", 2, m.start())
    elif m := search(r"\bup[- ]?slop"):
        add("heart", "slope", 1, m.start())
    if m := search(r"\b(?:major vessels?|vessels? colou?red)\b" + GAP + r"([0-3])\b"):
        add("heart", "ca", _num(m), m.start())
    elif m := search(r"\b(single|double|triple)[- ]vessel disease\b"):
        add("heart", "ca", {"single": 1, "double": 2, "triple": 3}[m.group(1).lower()], m.start())
    if m := search(r"\breversible (?:perfusion )?defect\b"):
        add("heart", "thal", 7, m.start())
    elif m := search(r"\bfixed (?:perfusion )?defect\b"):
        add("heart", "thal", 6, m.start())
    elif m := search(r"\b(?:thallium|thal|perfusion)\b[^\n]{0,25}\bnormal\b"):
        add("heart", "thal", 3, m.start())


def parse_named(text: str, out: ParseResult, features: dict[str, list[str]]) -> None:
    """Generic `feature name: value` lines, e.g. 'mean radius: 17.99' or 'chol = 233'."""
    have = {(f.dataset, f.feature) for f in out.fields}
    for ds, feats in features.items():
        for f in feats:
            if (ds, f) in have:
                continue
            label = re.escape(f).replace("_", "[ _]")
            if m := re.search(rf"(?<![\w ]){label}\s*[:=]\s*(-?\d+(?:\.\d+)?)", text, re.I | re.M):
                out.fields.append(Found(ds, f, float(m.group(1)), _line_of(text, m.start())))


# --------------------------------------------------------------------------- #
# Medications and diagnoses
# --------------------------------------------------------------------------- #
DRUG_CLASSES = {
    "antidiabetic": {
        "label": "Diabetes medication",
        "drugs": ["metformin", "glimepiride", "gliclazide", "glipizide", "glibenclamide",
                  "sitagliptin", "vildagliptin", "linagliptin", "teneligliptin", "saxagliptin",
                  "empagliflozin", "dapagliflozin", "canagliflozin", "pioglitazone",
                  "acarbose", "voglibose", "liraglutide", "semaglutide", "dulaglutide",
                  "insulin glargine", "insulin aspart", "insulin lispro", "insulin detemir",
                  "insulin degludec", "human insulin", "mixtard", "lantus", "novorapid",
                  "humalog", "januvia", "glycomet", "ozempic"],
        "notes": {
            "diabetes": "Already on diabetes treatment: glucose and insulin are lowered by the drug, "
                        "so the model, trained on untreated patients, may underestimate risk. "
                        "A prescription like this usually means diabetes is already diagnosed.",
            "heart": "Diabetes is a major cardiac risk factor; this model only sees it through "
                     "fasting blood sugar.",
        },
    },
    "statin": {
        "label": "Lipid-lowering",
        "drugs": ["atorvastatin", "rosuvastatin", "simvastatin", "pravastatin", "lovastatin",
                  "pitavastatin", "ezetimibe", "fenofibrate"],
        "notes": {"heart": "Cholesterol is being treated: the measured value is lower than the "
                           "patient's untreated level, so the model may underestimate risk."},
    },
    "beta_blocker": {
        "label": "Beta-blocker",
        "drugs": ["metoprolol", "atenolol", "bisoprolol", "carvedilol", "propranolol",
                  "nebivolol", "labetalol"],
        "notes": {"heart": "Beta-blockers blunt the heart-rate response to exercise. A low max "
                           "heart rate counts as a risk signal in this model, so risk may be "
                           "overestimated; resting BP is also treated."},
    },
    "antihypertensive": {
        "label": "Blood-pressure medication",
        "drugs": ["amlodipine", "nifedipine", "cilnidipine", "lisinopril", "enalapril", "ramipril",
                  "perindopril", "losartan", "telmisartan", "olmesartan", "valsartan",
                  "irbesartan", "hydrochlorothiazide", "chlorthalidone", "indapamide",
                  "spironolactone", "furosemide", "torsemide", "prazosin", "clonidine"],
        "notes": {"heart": "Blood pressure is treated: the reading understates the untreated level.",
                  "diabetes": "Blood pressure is treated: the diastolic reading understates the "
                              "untreated level."},
    },
    "antianginal": {
        "label": "Anti-anginal",
        "drugs": ["nitroglycerin", "glyceryl trinitrate", "isosorbide mononitrate",
                  "isosorbide dinitrate", "isosorbide", "ranolazine", "nicorandil",
                  "trimetazidine", "ivabradine"],
        "notes": {"heart": "Anti-anginal therapy implies known angina or coronary disease. "
                           "Record the chest-pain type accordingly."},
    },
    "antiplatelet": {
        "label": "Antiplatelet / anticoagulant",
        "drugs": ["aspirin", "ecosprin", "clopidogrel", "ticagrelor", "prasugrel", "warfarin",
                  "apixaban", "rivaroxaban", "dabigatran"],
        "notes": {"heart": "Often prescribed after a cardiac event or for established coronary "
                           "disease; the model does not see cardiac history."},
    },
    "corticosteroid": {
        "label": "Corticosteroid",
        "drugs": ["prednisolone", "prednisone", "dexamethasone", "methylprednisolone",
                  "hydrocortisone", "deflazacort"],
        "notes": {"diabetes": "Steroids raise blood glucose: a high reading may be partly "
                              "drug-induced, so the model may overestimate risk."},
    },
    "breast_cancer_therapy": {
        "label": "Breast-cancer therapy",
        "drugs": ["tamoxifen", "letrozole", "anastrozole", "exemestane", "trastuzumab",
                  "pertuzumab", "palbociclib", "ribociclib", "capecitabine"],
        "notes": {"breast_cancer": "Indicates current or previous breast-cancer treatment."},
    },
}

CONDITIONS = {
    "Diabetes": r"\b(?:t2dm|t1dm|diabetes mellitus|diabetic|type\s*[12] diabetes|\bdm\b)",
    "Hypertension": r"\b(?:hypertension|htn|high blood pressure)\b",
    "Coronary artery disease": r"\b(?:cad|ihd|coronary artery disease|ischa?emic heart|myocardial infarction|stemi|nstemi|unstable angina)\b",
    "Dyslipidaemia": r"\b(?:dyslipida?emia|hyperlipida?emia|hypercholesterola?emia)\b",
    "Breast lesion": r"\b(?:breast (?:lump|mass|lesion|carcinoma|cancer)|fibroadenoma|ductal carcinoma|bi-?rads)\b",
    "Obesity": r"\bobes(?:e|ity)\b",
}


def parse_medications(text: str, out: ParseResult) -> None:
    low = text.lower()
    seen = set()
    for cls, spec in DRUG_CLASSES.items():
        for drug in spec["drugs"]:
            m = re.search(r"\b" + re.escape(drug) + r"\b", low)
            if not m:
                continue
            key = drug.split()[0] if drug.startswith("insulin") else drug
            if key in seen or (drug == "isosorbide" and "isosorbide " in low[m.start():m.end() + 1]):
                continue
            seen.add(key)
            line = _line_of(text, m.start())
            dose = re.search(r"(\d+(?:\.\d+)?\s*(?:mg|mcg|µg|iu|units?))", line, re.I)
            freq = re.search(r"\b(od|bd|bid|tds|tid|qid|hs|sos|once daily|twice daily|"
                             r"1-0-1|1-0-0|0-0-1|1-1-1|0-1-0)\b", line, re.I)
            out.medications.append({
                "drug": drug.title(), "class": cls, "classLabel": spec["label"],
                "dose": dose.group(1) if dose else None,
                "frequency": freq.group(1).upper() if freq else None,
                "line": line, "notes": spec["notes"],
            })
    for name, pattern in CONDITIONS.items():
        if re.search(pattern, low):
            out.conditions.append(name)


def parse(text: str, source: str = "text", features: dict[str, list[str]] | None = None) -> ParseResult:
    text = text.replace("\r", "")
    out = ParseResult(source=source, text=text)
    parse_labs(text, out)
    if features:
        parse_named(text, out, features)
    parse_medications(text, out)
    if not out.fields and not out.medications:
        out.context.append("No lab values or medicines were recognised. Check the extracted "
                           "text below, or type the values in.")
    return out
