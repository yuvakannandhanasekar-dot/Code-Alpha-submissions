import io

import pytest

import report_parser as rp


def values(result):
    return {(f.dataset, f.feature): f.value for f in result.fields}


def test_sample_report_values(sample_report):
    v = values(rp.parse(sample_report))
    assert v[("heart", "age")] == 58 and v[("diabetes", "age")] == 58
    assert v[("heart", "sex")] == 1
    assert v[("heart", "trestbps")] == 148
    assert v[("diabetes", "blood_pressure")] == 94
    assert v[("heart", "fbs")] == 1          # 6.9 mmol/L = 124 mg/dL > 120
    assert v[("diabetes", "glucose")] == 196  # 2-h value, not the fasting one
    assert v[("heart", "chol")] == 262        # total, not HDL
    assert v[("diabetes", "insulin")] == 142
    assert v[("diabetes", "bmi")] == pytest.approx(29.1, abs=0.1)
    assert v[("heart", "thalach")] == 132
    assert v[("heart", "oldpeak")] == 2.1
    assert v[("heart", "slope")] == 2
    assert v[("heart", "exang")] == 1
    assert v[("heart", "restecg")] == 1
    assert v[("heart", "cp")] == 1


def test_sample_report_medications(sample_report):
    r = rp.parse(sample_report)
    drugs = {m["drug"]: m for m in r.medications}
    assert set(drugs) == {"Metformin", "Atorvastatin", "Metoprolol",
                          "Isosorbide Mononitrate", "Ecosprin"}
    assert drugs["Metformin"]["dose"] == "500 mg" and drugs["Metformin"]["frequency"] == "1-0-1"
    assert drugs["Metoprolol"]["class"] == "beta_blocker"
    assert "heart" in drugs["Atorvastatin"]["notes"]
    assert set(r.conditions) == {"Diabetes", "Hypertension"}
    assert any("HbA1c 6.8" in c for c in r.context)


def test_mmol_cholesterol_is_converted_and_hdl_ignored():
    v = values(rp.parse("HDL cholesterol 1.1 mmol/L\nTotal cholesterol 5.2 mmol/L"))
    assert v[("heart", "chol")] == round(5.2 * 38.67)


def test_hdl_alone_is_not_total_cholesterol():
    assert ("heart", "chol") not in values(rp.parse("HDL Cholesterol 45 mg/dL"))


def test_insulin_drug_is_not_a_lab_value():
    r = rp.parse("Inj Insulin glargine 10 units HS")
    assert ("diabetes", "insulin") not in values(r)
    assert r.medications[0]["class"] == "antidiabetic"


def test_named_features_for_breast_cancer():
    feats = {"breast_cancer": ["mean_radius", "worst_area"]}
    v = values(rp.parse("mean radius: 17.99\nworst_area = 2019", features=feats))
    assert v[("breast_cancer", "mean_radius")] == 17.99
    assert v[("breast_cancer", "worst_area")] == 2019


def test_nothing_found_gives_a_hint():
    r = rp.parse("Hello, see you next week.")
    assert not r.fields and not r.medications
    assert r.context


def test_pdf_text_extraction(sample_report):
    plt = pytest.importorskip("matplotlib.pyplot")
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.05, 0.95, sample_report, va="top", family="monospace", fontsize=8)
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf")
    plt.close(fig)
    text, source = rp.extract_text("report.pdf", buf.getvalue())
    assert source == "pdf"
    v = values(rp.parse(text))
    assert v[("heart", "chol")] == 262


def test_ocr_on_photo():
    pytest.importorskip("rapidocr_onnxruntime")
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype("arial.ttf", 30)
    except OSError:
        pytest.skip("Arial font not available")
    img = Image.new("RGB", (760, 160), "white")
    d = ImageDraw.Draw(img)
    d.text((20, 20), "Total Cholesterol: 245 mg/dL", fill="black", font=font)
    d.text((20, 90), "Tab. Atorvastatin 10 mg HS", fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    text, source = rp.extract_text("photo.png", buf.getvalue())
    r = rp.parse(text)
    assert source == "ocr"
    assert values(r)[("heart", "chol")] == 245
    assert r.medications[0]["drug"] == "Atorvastatin"
