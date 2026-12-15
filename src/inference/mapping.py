"""Suggest how uploaded column names map to the schema. Deterministic aliases first, then string similarity."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher

import pandas as pd

from src.features.schema import CRITICAL_INPUTS, INPUT_FIELDS, MODEL_INPUTS

OPTIONAL = {"customer_id": ("customer_id", "id", "client_id", "applicant_id", "application_id", "loan_id", "cust_id",
                            "customer_no", "customer_number"),
            "int_rate": ("int_rate", "interest_rate", "proposed_rate", "proposed_interest_rate", "rate", "apr")}
TARGETS = [*OPTIONAL, *MODEL_INPUTS]
OUTPUT_COLUMNS = {"default_probability", "predicted_pd", "pd", "risk_category", "expected_loss", "expected_credit_loss",
                  "expected_profit", "loan_status", "default", "target", "charged_off", "repayment_probability"}
MONTHLY = re.compile(r"(^|_)(monthly|month|per_month|pm)(_|$)")
OTHER_SCORES = ("cibil", "vantage", "experian_score", "equifax_score", "crif", "bureau_score")


def normalize(name: str) -> str:
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(name))
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


@dataclass
class Suggestion:
    source: str
    target: str | None
    score: float
    status: str        # "matched" | "confirm" | "ignored"
    note: str = ""


def suggest_mapping(columns) -> list[Suggestion]:
    """One suggestion per uploaded column. Anything that is not an exact known name needs confirmation."""
    alias = {a: t for t, names in OPTIONAL.items() for a in names}
    alias |= {a: f.name for f in INPUT_FIELDS for a in (f.name, *f.aliases)}
    taken: dict[str, str] = {}
    out: list[Suggestion] = []
    for col in columns:
        n = normalize(col)
        if n in OUTPUT_COLUMNS:
            out.append(Suggestion(col, None, 0, "ignored", "Model output or outcome, not an input"))
            continue
        if any(s in n for s in OTHER_SCORES):
            out.append(Suggestion(col, "fico_score", 0.5, "confirm", "Not a FICO score. Map it only if the values are FICO"))
            continue
        if MONTHLY.search(n) and re.search(r"income|salary|pay|wage|earning", n):
            out.append(Suggestion(col, "annual_inc", 0.8, "confirm", "Looks monthly. Choose the x12 conversion if it is"))
            continue
        target, score = alias.get(n), 1.0
        if target is None:
            target, score = max(((t, SequenceMatcher(None, n, a).ratio()) for a, t in alias.items()), key=lambda x: x[1])
        if score < 0.72:
            out.append(Suggestion(col, None, round(score, 2), "ignored", "No similar field"))
            continue
        status, note = ("matched", "") if score == 1.0 else ("confirm", "Similar name")
        if target == "annual_inc" and n == "income":
            status, note = "confirm", "Confirm this is annual income"
        elif n in ("score", "rate", "amount", "experience", "id"):
            status, note = "confirm" if n != "id" else "matched", "General name" if n != "id" else ""
        out.append(Suggestion(col, target, round(score, 2), status, note))
    # When several columns claim one target, keep the strongest and ask about the rest
    for s in sorted(out, key=lambda s: (s.status != "matched", -s.score)):
        if s.target is None:
            continue
        if s.target in taken:
            s.note, s.target, s.status = f"{taken[s.target]} already fills this field", None, "ignored"
        else:
            taken[s.target] = s.source
    return out


def apply_mapping(df: pd.DataFrame, mapping: dict[str, str | None], monthly_income: bool = False) -> pd.DataFrame:
    """Rename confirmed columns and drop the rest. `mapping` is uploaded name -> schema name."""
    chosen = {s: t for s, t in mapping.items() if t}
    dup = [t for t in set(chosen.values()) if list(chosen.values()).count(t) > 1]
    if dup:
        raise ValueError(f"Two columns are mapped to the same field: {', '.join(sorted(dup))}")
    out = df[list(chosen)].rename(columns=chosen)
    if monthly_income and "annual_inc" in out:
        from src.features.engineering import parse_number
        out["annual_inc"] = parse_number(out["annual_inc"]) * 12
    return out


def missing_required(mapping: dict[str, str | None]) -> dict[str, list[str]]:
    have = {t for t in mapping.values() if t}
    return {"critical": [c for c in CRITICAL_INPUTS if c not in have],
            "imputable": [c for c in MODEL_INPUTS if c not in have and c not in CRITICAL_INPUTS]}


def as_frame(suggestions: list[Suggestion]) -> pd.DataFrame:
    return pd.DataFrame([asdict(s) for s in suggestions])
