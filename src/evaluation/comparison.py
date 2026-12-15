"""Traditional rules, ML policy and optimized lending on the same held-out historical loans."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.finance.engine import Assumptions, evaluate_loans, outcome_profit
from src.optimization.portfolio import Constraints, greedy, optimize, rule_based_mask
from src.policies.engine import Policy, apply_policy


def compare(d: pd.DataFrame, a: Assumptions, policy: Policy, budget_share: float = 0.3, time_limit: float = 60) -> dict:
    """`d` holds test loans with inputs, predicted_pd, int_rate and the observed target.

    Every approach gets the same applicants in the same order and the same budget and limits.
    """
    d = d.reset_index(drop=True).assign(customer_id=lambda x: x.index.astype(str))
    f = evaluate_loans(d["predicted_pd"], d["loan_amnt"], d["term"], a, d["int_rate"])
    d = pd.concat([d, f], axis=1)
    d = pd.concat([d, apply_policy(d, policy)], axis=1)
    c = Constraints(budget=float(budget_share * d["loan_amnt"].sum()), max_portfolio_pd=policy.max_portfolio_pd,
                    max_purpose_share=0.65, time_limit_s=time_limit)
    trad = rule_based_mask(d)
    ml = (d["policy_status"] == "Eligible under policy").to_numpy()
    order = np.arange(len(d))
    no_pd = Constraints(budget=c.budget, max_purpose_share=c.max_purpose_share)   # rules alone cannot see a PD limit
    o = optimize(d, c)
    y, rows = d["target"].to_numpy(), []
    for name, accept, chosen in (("Traditional rules", trad, greedy(d, no_pd, order, trad)),
                                 ("ML policy", ml, greedy(d, c, order, ml)), ("Optimized lending", ml, o["chosen"])):
        s = d[chosen]
        rows.append({"approach": name, "applicants_passing": int(accept.sum()), "pass_rate": float(accept.mean()),
                     "defaults_screened_out": float(1 - y[accept].sum() / y.sum()),
                     "funded_loans": int(chosen.sum()), "capital_utilization": float(s["loan_amnt"].sum() / c.budget),
                     "observed_charge_off_rate_funded": float(y[chosen].mean()),
                     "expected_credit_loss": float(s["expected_credit_loss"].sum()),
                     "expected_profit": float(s["expected_profit"].sum()),
                     "simulated_profit_given_outcomes": float(outcome_profit(y[chosen], s["loan_amnt"], s["term"], a, s["int_rate"]).sum())})
    return {"rows": rows, "applicants": len(d), "budget": c.budget, "budget_share": budget_share, "solver": o["status"],
            "observed_charge_off_rate_all": float(y.mean()), "policy": policy.to_dict(), "constraints": c.to_dict(),
            "rules": {"min_fico": 690, "max_dti": 25.0, "max_lti": 0.35}}
