import io


def test_pages(client):
    assert client.get("/").status_code == 200
    assert client.get("/web/app.js").status_code == 200
    assert client.get("/favicon.ico").status_code == 200


def test_health(client):
    r = client.get("/api/health").get_json()
    assert r["status"] == "ok" and len(r["models"]) == 3


def test_predict_and_screen(client):
    r = client.post("/api/predict", json={"dataset": "diabetes", "values": {"glucose": 180}})
    assert r.status_code == 200 and r.get_json()["band"] in {"low", "moderate", "high", "very high"}
    s = client.post("/api/screen", json={"heart": {"age": 60}, "diabetes": {}, "breast_cancer": {}})
    assert set(s.get_json()) == {"heart", "diabetes", "breast_cancer"}


def test_validation_errors_are_json(client):
    cases = [
        client.post("/api/predict", json={"dataset": "liver", "values": {}}),
        client.post("/api/predict", json={"dataset": "heart", "values": [1, 2]}),
        client.post("/api/predict", data="not json", content_type="text/plain"),
        client.post("/api/sweep", json={"dataset": "heart", "values": {}, "feature": "glucose"}),
        client.post("/api/parse", json={"text": "   "}),
        client.post("/api/parse", data={"file": (io.BytesIO(b""), "empty.txt")}),
    ]
    for r in cases:
        assert r.status_code == 400, r.get_data(as_text=True)
        assert "error" in r.get_json()


def test_unknown_api_route_is_json_404(client):
    r = client.get("/api/nope")
    assert r.status_code == 404 and "error" in r.get_json()


def test_parse_text_and_upload(client, sample_report):
    r = client.post("/api/parse", json={"text": sample_report}).get_json()
    assert len(r["fields"]) >= 15 and len(r["medications"]) == 5
    up = client.post("/api/parse", data={"file": (io.BytesIO(sample_report.encode()), "report.txt")})
    assert up.status_code == 200 and up.get_json()["source"] == "text"


def test_corrupt_pdf_is_a_clean_error(client):
    r = client.post("/api/parse", data={"file": (io.BytesIO(b"%PDF-1.4 garbage"), "bad.pdf")})
    assert r.status_code == 400 and "error" in r.get_json()
