"""Loan selection as a 0-1 linear programme, solved with HiGHS through SciPy.

maximise    sum_i profit_i x_i
subject to  sum_i L_i x_i                  <= B            capital
            sum_i ECL_i x_i                <= E            loss budget
            sum_i L_i (PD_i - PDmax) x_i   <= 0            exposure-weighted PD <= PDmax, made linear
            sum_{i in k} L_i x_i           <= s * B        concentration, for each loan purpose k
            x_i = 0 if L_i > cap, or the applicant is not eligible or not cleared
            x_i in {0, 1}
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import LinearConstraint, linprog, milp
from scipy.sparse import csr_matrix, vstack

from src.policies.engine import ELIGIBLE, REVIEW


@dataclass(frozen=True)
class Constraints:
    budget: float
    max_expected_loss: float | None = None
    max_portfolio_pd: float | None = None
    max_per_customer: float | None = None
    max_purpose_share: float | None = None       # share of the budget
    time_limit_s: float = 20.0
    mip_gap: float = 5e-4

    def __post_init__(self):
        if not self.budget > 0:
            raise ValueError("The lending budget must be above zero")
        for n in ("max_expected_loss", "max_per_customer"):
            v = getattr(self, n)
            if v is not None and v < 0:
                raise ValueError(f"{n} cannot be negative")
        for n in ("max_portfolio_pd", "max_purpose_share"):
            v = getattr(self, n)
            if v is not None and not 0 < v <= 1:
                raise ValueError(f"{n} must be between 0 and 1")

    def to_dict(self):
        return asdict(self)


def candidates(d: pd.DataFrame, c: Constraints, cleared_ids=()) -> np.ndarray:
    """Applicants the optimizer may choose. Manual review cases need explicit clearance."""
    ok = (d["policy_status"] == ELIGIBLE) | ((d["policy_status"] == REVIEW) & d["customer_id"].isin(list(cleared_ids)))
    ok &= d["expected_profit"].notna()
    if c.max_per_customer is not None:
        ok &= d["loan_amnt"] <= c.max_per_customer
    return ok.to_numpy()


def _rows(d: pd.DataFrame, c: Constraints):
    """Constraint matrix A x <= b with a name per row."""
    L, p, e = (d[k].to_numpy(float) for k in ("loan_amnt", "predicted_pd", "expected_credit_loss"))
    A, b, names = [L], [c.budget], ["Lending budget"]
    if c.max_expected_loss is not None:
        A.append(e), b.append(c.max_expected_loss), names.append("Expected loss budget")
    if c.max_portfolio_pd is not None:
        A.append(L * (p - c.max_portfolio_pd)), b.append(0.0), names.append("Portfolio default probability")
    if c.max_purpose_share is not None:
        for k in sorted(d["purpose"].dropna().unique()):
            A.append(L * (d["purpose"] == k).to_numpy()), b.append(c.max_purpose_share * c.budget)
            names.append(f"Concentration: {k}")
    return np.vstack(A), np.array(b, float), names


def summarize(d: pd.DataFrame, chosen: np.ndarray, c: Constraints) -> dict:
    s = d[chosen]
    L = float(s["loan_amnt"].sum())
    return {"selected": int(chosen.sum()), "capital_allocated": L, "capital_remaining": float(c.budget - L),
            "capital_utilization": L / c.budget, "expected_profit": float(s["expected_profit"].sum()),
            "expected_credit_loss": float(s["expected_credit_loss"].sum()),
            "portfolio_pd": float((s["loan_amnt"] * s["predicted_pd"]).sum() / L) if L else 0.0}


def optimize(d: pd.DataFrame, c: Constraints, cleared_ids=()) -> dict:
    """Solve and report honestly: optimal within the gap, best found in the time limit, or infeasible."""
    t0 = time.perf_counter()
    d = d.reset_index(drop=True)
    idx = np.flatnonzero(candidates(d, c, cleared_ids))
    chosen = np.zeros(len(d), bool)
    base = {"candidates": int(len(idx)), "solver": "HiGHS via scipy.optimize.milp"}
    if len(idx) == 0:
        return {**base, "status": "No eligible candidates", "feasible": False, "proven_optimal": False, "gap": None,
                "runtime_s": time.perf_counter() - t0, "chosen": chosen, "constraints": [], **summarize(d, chosen, c)}
    q = d.iloc[idx]
    A, b, names = _rows(q, c)
    profit = q["expected_profit"].to_numpy(float)
    scale_ = np.maximum(np.abs(A).max(axis=1), 1e-9)               # row scaling keeps the solver well conditioned
    res = milp(-profit, constraints=LinearConstraint(csr_matrix(A / scale_[:, None]), -np.inf, b / scale_),
               integrality=np.ones(len(idx)), bounds=(0, 1),
               options={"time_limit": float(c.time_limit_s), "mip_rel_gap": float(c.mip_gap)})
    if res.x is None:
        msg = "Infeasible" if res.status == 2 else "No solution found within the time limit"
        return {**base, "status": msg, "feasible": False, "proven_optimal": False, "gap": None,
                "runtime_s": time.perf_counter() - t0, "chosen": chosen, "constraints": [], **summarize(d, chosen, c)}
    x = res.x > 0.5
    if np.any(A @ x > b + 1e-6 * np.maximum(1, np.abs(b)) + 1e-3):  # rounding must not break a limit
        x = _repair(x, A, b, profit)
    chosen[idx[x]] = True
    gap = float(res.mip_gap) if res.mip_gap is not None else None
    use = A @ x
    status = (f"Optimal (proven within a {max(gap or 0, 0):.3%} gap)" if res.status == 0
              else "Best solution found in the time limit, not proven optimal")
    return {**base, "status": status, "feasible": True, "proven_optimal": bool(res.status == 0), "gap": gap,
            "upper_bound": float(-res.mip_dual_bound) if res.mip_dual_bound is not None else None,
            "runtime_s": time.perf_counter() - t0, "chosen": chosen,
            "constraints": [{"constraint": n, "used": float(u), "limit": float(v), "binding": bool(v - u <= 0.01 * max(abs(v), 1))}
                            for n, u, v in zip(names, use, b)], **summarize(d, chosen, c)}


def _repair(x, A, b, profit):
    """Drop the least profitable loans until every limit holds."""
    x = x.copy()
    for i in sorted(np.flatnonzero(x), key=lambda i: profit[i]):
        if np.all(A @ x <= b + 1e-9):
            break
        x[i] = False
    return x


def greedy(d: pd.DataFrame, c: Constraints, order: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Fund applicants in the given order, skipping any that would break a limit."""
    d = d.reset_index(drop=True)
    A, b, _ = _rows(d.assign(expected_credit_loss=d["expected_credit_loss"].fillna(0),
                             predicted_pd=d["predicted_pd"].fillna(1)), c)
    used, chosen = np.zeros(len(b)), np.zeros(len(d), bool)
    for i in order:
        if allowed[i] and np.all(used + A[:, i] <= b + 1e-9):
            used += A[:, i]
            chosen[i] = True
    return chosen


def rule_based_mask(d: pd.DataFrame, min_fico=690, max_dti=25.0, max_lti=0.35) -> np.ndarray:
    """Traditional screen: credit score, debt-to-income and loan-to-income only. No model."""
    return ((d["fico_score"] >= min_fico) & (d["dti"] <= max_dti)
            & (d["loan_amnt"] / d["annual_inc"] <= max_lti)).fillna(False).to_numpy()


def compare_strategies(d: pd.DataFrame, c: Constraints, cleared_ids=(), rules: dict | None = None,
                       optimized: dict | None = None) -> pd.DataFrame:
    """Every strategy under the same limits. ML strategies share one candidate list; the traditional one uses its own rules."""
    d = d.reset_index(drop=True)
    opt = optimized or optimize(d, c, cleared_ids)
    ok, n = candidates(d, c, cleared_ids), np.arange(len(d))
    trad = rule_based_mask(d, **(rules or {})) & d["expected_profit"].notna().to_numpy()
    if c.max_per_customer is not None:
        trad &= (d["loan_amnt"] <= c.max_per_customer).to_numpy()
    plans = [("Optimized portfolio", opt["chosen"]),
             ("First come, first served", greedy(d, c, n, ok)),
             ("Lowest predicted risk first", greedy(d, c, np.argsort(d["predicted_pd"].fillna(2).to_numpy(), kind="stable"), ok)),
             ("Highest expected profit first", greedy(d, c, np.argsort(-d["expected_profit"].fillna(-1e12).to_numpy(), kind="stable"), ok)),
             ("Traditional rules", greedy(d, c, n, trad))]
    return pd.DataFrame([{"strategy": s, **summarize(d, m, c)} for s, m in plans])


def lp_bound(d: pd.DataFrame, c: Constraints, cleared_ids=()) -> float:
    """Profit of the relaxed problem where x may be fractional. No whole-loan portfolio can beat it."""
    d = d.reset_index(drop=True)
    q = d[candidates(d, c, cleared_ids)]
    A, b, _ = _rows(q, c)
    r = linprog(-q["expected_profit"].to_numpy(float), A_ub=vstack([csr_matrix(A)]), b_ub=b, bounds=(0, 1), method="highs")
    return float(-r.fun)
