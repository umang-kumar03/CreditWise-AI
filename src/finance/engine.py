"""Financial risk engine: turns a predicted PD and stated assumptions into dollar estimates.

Horizon: the full contract term, matching the model's outcome (charged off at any time before maturity).

Notation, per loan:  P principal, n months, r annual rate, BY contractual balance-years (sum of opening
balances / 12). Contractual interest is r * BY. Borrowers repay early or default, so only a share of BY is
realised: phi_R for repaid loans and phi_D for charged-off loans.

  E[BY]       = BY * ((1 - PD) * phi_R + PD * phi_D)
  E[interest] = r * E[BY]              interest is earned only while a balance is outstanding
  funding     = c * E[BY]              and is funded only while it is outstanding
  ECL         = PD * LGD * EAD         EAD = ead_factor * P, LGD = net principal lost / original principal
  E[profit]   = E[interest] - ECL - funding - operating cost

Principal repayments never enter income. Interest collected before default is counted once, in E[interest], and
principal lost is counted once, in ECL.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd

from src.utils.config import ARTIFACTS, load_config

EMPIRICAL_PATH = ARTIFACTS / "metadata" / "financial_assumptions.json"
# Used only when the empirical file is missing.
_FALLBACK = {"lgd_pct": {"36": 60.0, "60": 70.0}, "phi_repaid": {"36": 0.80, "60": 0.60},
             "phi_default": {"36": 0.45, "60": 0.40}}


def _empirical() -> dict:
    if EMPIRICAL_PATH.exists():
        return json.loads(EMPIRICAL_PATH.read_text(encoding="utf-8"))
    return _FALLBACK


@dataclass(frozen=True)
class Assumptions:
    """Financial parameters chosen by the user. None of them feeds the PD model."""
    interest_rate_pct: float = 13.0
    funding_cost_pct: float = 3.0          # annual, on the outstanding balance
    operating_cost_pct: float = 1.0        # one-off, on principal
    lgd_36_pct: float = 60.0
    lgd_60_pct: float = 70.0
    ead_factor: float = 1.0
    phi_repaid_36: float = 0.80
    phi_repaid_60: float = 0.60
    phi_default_36: float = 0.45
    phi_default_60: float = 0.40

    def __post_init__(self):
        for name, lo, hi in (("interest_rate_pct", 0, 100), ("funding_cost_pct", 0, 100), ("operating_cost_pct", 0, 100),
                             ("lgd_36_pct", 0, 100), ("lgd_60_pct", 0, 100), ("ead_factor", 0, 2),
                             ("phi_repaid_36", 0, 1), ("phi_repaid_60", 0, 1), ("phi_default_36", 0, 1),
                             ("phi_default_60", 0, 1)):
            v = getattr(self, name)
            if not (lo <= v <= hi):
                raise ValueError(f"{name} must be between {lo} and {hi}, got {v}")

    def with_(self, **kw) -> "Assumptions":
        return replace(self, **kw)

    def to_dict(self) -> dict:
        return asdict(self)


def default_assumptions() -> Assumptions:
    c, e = load_config()["finance_defaults"], _empirical()
    return Assumptions(
        interest_rate_pct=c["interest_rate_pct"], funding_cost_pct=c["funding_cost_pct"],
        operating_cost_pct=c["operating_cost_pct"], ead_factor=c["ead_factor"],
        lgd_36_pct=e["lgd_pct"]["36"], lgd_60_pct=e["lgd_pct"]["60"],
        phi_repaid_36=e["phi_repaid"]["36"], phi_repaid_60=e["phi_repaid"]["60"],
        phi_default_36=e["phi_default"]["36"], phi_default_60=e["phi_default"]["60"])


def monthly_installment(principal, annual_rate_pct, months):
    """A = P i / (1 - (1 + i)^-n), with the i -> 0 limit P / n."""
    P, n = np.asarray(principal, float), np.asarray(months, float)
    i = np.asarray(annual_rate_pct, float) / 1200
    with np.errstate(divide="ignore", invalid="ignore"):
        a = P * i / (1 - np.power(1 + i, -n))
    return np.where(np.abs(i) < 1e-12, P / n, a)


def balance_years(principal, annual_rate_pct, months):
    """Sum of opening balances over the schedule / 12. Closed form, so interest = r * BY exactly."""
    P, n = np.asarray(principal, float), np.asarray(months, float)
    r = np.asarray(annual_rate_pct, float) / 100
    A = monthly_installment(P, annual_rate_pct, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        by = (A * n - P) / r
    return np.where(r < 1e-9, P * (n + 1) / 24, by)


def amortization_schedule(principal: float, annual_rate_pct: float, months: int) -> pd.DataFrame:
    A, i = float(monthly_installment(principal, annual_rate_pct, months)), annual_rate_pct / 1200
    rows, bal = [], float(principal)
    for m in range(1, int(months) + 1):
        interest = bal * i
        principal_part = min(A - interest, bal) if m < months else bal
        rows.append((m, bal, interest + principal_part, interest, principal_part, bal - principal_part))
        bal -= principal_part
    return pd.DataFrame(rows, columns=["month", "opening_balance", "payment", "interest", "principal", "closing_balance"])


def expected_credit_loss(pd_, lgd, ead):
    """ECL = PD x LGD x EAD, all as decimals and dollars."""
    p, loss, exposure = (np.asarray(v, float) for v in (pd_, lgd, ead))
    # NaN marks an incomplete application and must propagate to the result.
    if np.any((p < 0) | (p > 1) | (loss < 0) | (loss > 1)):
        raise ValueError("PD and LGD must be between 0 and 1")
    if np.any((exposure < 0) | np.isinf(exposure)):
        raise ValueError("EAD must be nonnegative and finite")
    return p * loss * exposure


def _by_term(term, v36, v60):
    """36- and 60-month values, linearly interpolated or held flat for other terms."""
    return np.interp(np.asarray(term, float), [36, 60], [v36, v60])


def evaluate_loans(pd_, principal, term, a: Assumptions, interest_rate_pct=None) -> pd.DataFrame:
    """All financial outputs for a vector of loans. Per-loan rates override the assumed rate where present."""
    p, P, n = np.asarray(pd_, float), np.asarray(principal, float), np.asarray(term, float)
    r = np.full_like(P, a.interest_rate_pct)
    if interest_rate_pct is not None:
        own = np.asarray(interest_rate_pct, float)
        r = np.where(np.isfinite(own), own, r)
    by = balance_years(P, r, n)
    phi_r, phi_d = _by_term(n, a.phi_repaid_36, a.phi_repaid_60), _by_term(n, a.phi_default_36, a.phi_default_60)
    lgd = _by_term(n, a.lgd_36_pct, a.lgd_60_pct) / 100
    ead = a.ead_factor * P
    e_by = by * ((1 - p) * phi_r + p * phi_d)
    interest, funding = r / 100 * e_by, a.funding_cost_pct / 100 * e_by
    ecl, opex = expected_credit_loss(p, lgd, ead), a.operating_cost_pct / 100 * P
    margin = (r - a.funding_cost_pct) / 100 * by
    slope = margin * (phi_r - phi_d) + lgd * ead                 # profit is linear in PD
    with np.errstate(divide="ignore", invalid="ignore"):
        breakeven = np.where(slope > 0, (margin * phi_r - opex) / slope, np.nan)
    return pd.DataFrame({
        "interest_rate_pct": r, "installment": monthly_installment(P, r, n), "lgd": lgd, "ead": ead,
        "expected_interest_income": interest, "funding_cost": funding, "operating_cost": opex,
        "expected_credit_loss": ecl, "expected_profit": interest - ecl - funding - opex,
        "expected_return_pct": (interest - ecl - funding - opex) / P * 100,
        "breakeven_pd": np.clip(breakeven, 0, 1)})


def outcome_profit(defaulted, principal, term, a: Assumptions, interest_rate_pct=None) -> np.ndarray:
    """Profit of the repay or default scenario given the observed outcome. A simulation, not booked profit."""
    return evaluate_loans(np.asarray(defaulted, float), principal, term, a, interest_rate_pct)["expected_profit"].to_numpy()


def rate_scenarios(pd_: float, principal: float, term: int, rates, a: Assumptions) -> pd.DataFrame:
    """Compare interest rates at a fixed PD. The model does not use the rate, so PD stays the same by design."""
    rates = np.asarray(list(rates), float)
    k = len(rates)
    return evaluate_loans(np.full(k, pd_), np.full(k, principal), np.full(k, term), a, rates)


def estimate_from_repayments(con) -> dict:
    """Measure LGD and the realised share of contractual interest on genuine, mature repayment records."""
    d = con.execute("""select * from repayment where loan_amnt > 0 and int_rate > 0
        and term in (36, 60) and issue_d between '2010-01-01' and ?""",
                    [load_config()["cohort"]["train_end"]]).df()
    d["contract_interest"] = d["int_rate"] / 100 * balance_years(d["loan_amnt"], d["int_rate"], d["term"])
    out = {"lgd_pct": {}, "phi_repaid": {}, "phi_default": {}, "loans": {}}
    for t in (36, 60):
        g = d[d["term"] == t]
        bad, good = g[g["loan_status"] == "Charged Off"], g[g["loan_status"] == "Fully Paid"]
        lost = bad["loan_amnt"] - bad["total_rec_prncp"] - (bad["recoveries"] - bad["collection_recovery_fee"])
        out["lgd_pct"][str(t)] = round(100 * float(lost.sum() / bad["loan_amnt"].sum()), 1)
        out["phi_repaid"][str(t)] = round(float(good["total_rec_int"].sum() / good["contract_interest"].sum()), 3)
        out["phi_default"][str(t)] = round(float(bad["total_rec_int"].sum() / bad["contract_interest"].sum()), 3)
        out["loans"][str(t)] = {"repaid": int(len(good)), "charged_off": int(len(bad))}
    out["definition"] = ("Dollar-weighted. LGD = (principal - principal received - recoveries net of fees) / principal. "
                         "phi = interest received / contractual interest. Mature loans issued from 2010 through the training cutoff.")
    return out
