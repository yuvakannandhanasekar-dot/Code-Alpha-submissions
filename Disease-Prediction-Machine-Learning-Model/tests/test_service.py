import pytest

from service import DATASETS


@pytest.mark.parametrize("name", DATASETS)
def test_typical_patients_are_ordered(engine, name):
    """The typical diseased patient must score above the typical healthy one."""
    healthy, sick = engine.presets[name]
    p0 = engine.predict(name, healthy["values"])["probability"]
    p1 = engine.predict(name, sick["values"])["probability"]
    assert 0 <= p0 < p1 <= 1
    assert p0 < engine.bundles[name]["threshold"] <= p1


@pytest.mark.parametrize("name", DATASETS)
def test_empty_input_is_imputed(engine, name):
    r = engine.predict(name, {})
    assert 0 <= r["probability"] <= 1
    assert r["contributions"] == []
    assert len(r["imputed"]) == len(engine.bundles[name]["features"])
    assert r["completeness"] == 0


def test_bad_values_are_ignored(engine):
    r = engine.predict("heart", {"age": "abc", "chol": None, "trestbps": "", "unknown": 5, "thalach": 150})
    assert [c["feature"] for c in r["contributions"]] == ["thalach"]


def test_contributions_sorted_and_flags(engine):
    r = engine.predict("heart", {"age": 60, "chol": 290, "trestbps": 165, "thalach": 120, "oldpeak": 2.5})
    deltas = [abs(c["delta"]) for c in r["contributions"]]
    assert deltas == sorted(deltas, reverse=True)
    assert r["flags"]["chol"]["tone"] == "bad"
    assert r["flags"]["trestbps"]["label"] == "stage 2 HTN"
    assert "age-predicted" in r["flags"]["thalach"]["label"]


def test_what_if_suggestions(engine):
    r = engine.predict("diabetes", {"glucose": 190, "bmi": 36, "age": 45})
    feats = {w["feature"] for w in r["whatIf"]}
    assert {"glucose", "bmi", "all"} <= feats
    combined = next(w for w in r["whatIf"] if w["feature"] == "all")
    assert combined["probability"] < r["probability"]


def test_sweep(engine):
    s = engine.sweep("diabetes", {"bmi": 30}, "glucose")
    assert len(s["x"]) == len(s["p"]) == 40
    assert s["p"][-1] > s["p"][0]  # higher glucose, higher risk
    cat = engine.sweep("heart", {}, "cp")
    assert cat["x"] == [1, 2, 3, 4]


def test_meta_shape(engine):
    m = engine.meta()
    assert set(m) == set(DATASETS)
    for name, d in m.items():
        assert d["fields"] and d["presets"] and 0 < d["threshold"] < 1
        assert d["metrics"]["testAuc"] > 0.75
