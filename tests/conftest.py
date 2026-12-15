import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features.schema import INPUT_FIELDS  # noqa: E402
from src.finance.engine import default_assumptions  # noqa: E402
from src.inference.assessment import assess  # noqa: E402
from src.inference.predictor import Predictor  # noqa: E402
from src.policies.engine import preset_policies  # noqa: E402


@pytest.fixture(scope="session")
def predictor():
    return Predictor.load()


@pytest.fixture(scope="session")
def assumptions():
    return default_assumptions()


@pytest.fixture(scope="session")
def policies(predictor):
    return preset_policies(predictor.meta["thresholds"])


@pytest.fixture
def customer():
    return {"customer_id": "C-1", **{f.name: f.default for f in INPUT_FIELDS}, "int_rate": 11.5}


@pytest.fixture(scope="session")
def sample():
    return pd.read_csv(ROOT / "data" / "samples" / "synthetic_1000_customers.csv")


@pytest.fixture(scope="session")
def batch(predictor, assumptions, policies, sample):
    return assess(predictor, sample, assumptions, policies["Balanced"])[0]
