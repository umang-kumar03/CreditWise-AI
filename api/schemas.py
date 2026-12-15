"""Request and response models. Field limits come from the shared feature schema."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from src.features.schema import HOME_OWNERSHIP, INPUT_FIELDS, PURPOSES
from src.utils.config import load_config

MAX_ROWS = load_config()["api"]["max_batch_rows"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _customer() -> type[BaseModel]:
    f: dict = {"customer_id": (str | None, Field(None, max_length=64))}
    for x in INPUT_FIELDS:
        if x.name == "home_ownership":
            t: type = Literal[tuple(HOME_OWNERSHIP)]  # type: ignore[valid-type]
        elif x.name == "purpose":
            t = Literal[tuple(PURPOSES)]  # type: ignore[valid-type]
        else:
            t = float
        kw = {} if x.kind == "category" else {"ge": x.lo, "le": x.hi}
        f[x.name] = (t, Field(description=x.description, **kw)) if x.critical else (t | None, Field(None, description=x.description, **kw))
    f["int_rate"] = (float | None, Field(None, ge=0, le=100, description="Proposed annual rate in percent. Financial estimates only"))
    return create_model("Customer", __base__=Strict, **f)


Customer = _customer()


class FinanceInput(Strict):
    """Optional overrides. Anything left out uses the measured or configured default."""
    interest_rate_pct: float | None = Field(None, ge=0, le=100)
    funding_cost_pct: float | None = Field(None, ge=0, le=100)
    operating_cost_pct: float | None = Field(None, ge=0, le=100)
    lgd_36_pct: float | None = Field(None, ge=0, le=100)
    lgd_60_pct: float | None = Field(None, ge=0, le=100)
    ead_factor: float | None = Field(None, ge=0, le=2)


PolicyName = Literal["Conservative", "Balanced", "Aggressive"]


class PredictRequest(Strict):
    customer: Customer
    assumptions: FinanceInput = FinanceInput()
    policy: PolicyName = "Balanced"
    explain: bool = True


class BatchRequest(Strict):
    customers: list[Customer] = Field(min_length=1, max_length=MAX_ROWS)
    assumptions: FinanceInput = FinanceInput()
    policy: PolicyName = "Balanced"


class WhatIfRequest(Strict):
    customer: Customer
    changes: dict[str, float | str] = Field(description="Model inputs to change, for example {'loan_amnt': 12000}")
    new_interest_rate_pct: float | None = Field(None, ge=0, le=100)
    assumptions: FinanceInput = FinanceInput()
    policy: PolicyName = "Balanced"


class OptimizeRequest(BatchRequest):
    budget: float = Field(gt=0)
    max_expected_loss: float | None = Field(None, ge=0)
    max_portfolio_pd: float | None = Field(None, gt=0, le=1)
    max_per_customer: float | None = Field(None, ge=0)
    max_purpose_share: float | None = Field(None, gt=0, le=1)
    cleared_ids: list[str] = []
    time_limit_s: float = Field(20, gt=0, le=60)


class ScenarioInput(Strict):
    name: str = Field("Custom", max_length=40)
    pd_multiplier: float = Field(1.0, ge=0, le=20)
    lgd_add_pts: float = Field(0, ge=-100, le=100)
    funding_add_pts: float = Field(0, ge=-100, le=100)
    exposure_factor: float = Field(1.0, gt=0, le=5)


class StressRequest(BatchRequest):
    scenarios: list[ScenarioInput] | None = Field(None, max_length=10)


class Driver(BaseModel):
    feature: str
    label: str
    value: str
    contribution: float


class Assessment(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    customer_id: str
    predicted_pd: float | None
    repayment_probability: float | None
    risk_category: str
    installment: float | None
    interest_rate_pct: float | None
    expected_interest_income: float | None
    expected_credit_loss: float | None
    expected_profit: float | None
    breakeven_pd: float | None
    policy_status: str
    policy_reason: str
    imputed: str
    model_version: str


class PredictResponse(BaseModel):
    assessment: Assessment
    increasing: list[Driver] = []
    reducing: list[Driver] = []
    explanation: str | None = None
    disclaimer: str


class BatchResponse(BaseModel):
    results: list[Assessment]
    invalid: list[dict]
    summary: dict
