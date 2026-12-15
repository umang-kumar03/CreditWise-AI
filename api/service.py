"""Glue between HTTP and the shared engines. No scoring or financial logic lives here."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from fastapi import HTTPException

from api.schemas import Assessment, BaseModel
from src.finance.engine import Assumptions, default_assumptions
from src.inference.assessment import assess
from src.inference.predictor import ArtifactsUnavailable, Predictor
from src.policies.engine import Policy, preset_policies

DISCLAIMER = "Decision support only. A qualified person makes the final decision."


@lru_cache(maxsize=1)
def _load() -> Predictor:
    return Predictor.load()


def predictor() -> Predictor:
    try:
        return _load()
    except ArtifactsUnavailable as e:
        raise HTTPException(503, f"Prediction is switched off. {e}") from e


def assumptions(x: BaseModel) -> Assumptions:
    return default_assumptions().with_(**x.model_dump(exclude_none=True))


def policy(name: str) -> Policy:
    return preset_policies(predictor().meta["thresholds"])[name]


def clean(v):
    """JSON-safe values: numpy scalars to Python, NaN to null."""
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.generic):
        v = v.item()
    return None if v is None or v is pd.NA or (isinstance(v, float) and not np.isfinite(v)) else v


def records(d: pd.DataFrame) -> list[dict]:
    return clean(d.to_dict("records"))


def to_assessments(d: pd.DataFrame) -> list[Assessment]:
    return [Assessment(**r) for r in records(d[list(Assessment.model_fields)])]


def run(customers, fin, policy_name):
    d = pd.DataFrame([c.model_dump() for c in customers])
    if d["customer_id"].isna().all():
        d = d.drop(columns="customer_id")
    return assess(predictor(), d, assumptions(fin), policy(policy_name))
