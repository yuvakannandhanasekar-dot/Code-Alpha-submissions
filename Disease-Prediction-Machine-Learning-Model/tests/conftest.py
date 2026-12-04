import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def engine():
    from service import Engine
    return Engine()


@pytest.fixture(scope="session")
def client(engine):
    from app import create_app
    app = create_app(engine)
    app.config["TESTING"] = True
    return app.test_client()


SAMPLE_REPORT = """CITY DIAGNOSTICS - LAB REPORT
Patient: Mr. Ravi K        Age: 58 Years      Sex: Male
BP: 148/94 mmHg    Weight: 84 kg    Height: 170 cm
Fasting Blood Glucose ............ 6.9 mmol/L
2 hr Post-prandial glucose ....... 196 mg/dL
HbA1c ............................ 6.8 %
Total Cholesterol ................ 262 mg/dL
HDL Cholesterol .................. 36 mg/dL
Serum Insulin (2 hr) ............. 142 uIU/mL
Treadmill test: max heart rate achieved 132 bpm, ST depression 2.1 mm, flat ST slope
Exercise induced angina: yes
ECG: ST-T wave abnormality
Chest pain: typical angina on exertion
Impression: Hypertension, Type 2 diabetes mellitus
Rx
1. Tab Metformin 500 mg 1-0-1
2. Tab Atorvastatin 20 mg HS
3. Tab Metoprolol 25 mg BD
4. Tab Isosorbide mononitrate 30 mg OD
5. Tab Ecosprin 75 mg OD
"""


@pytest.fixture
def sample_report():
    return SAMPLE_REPORT
