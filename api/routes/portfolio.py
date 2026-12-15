from __future__ import annotations

from fastapi import APIRouter

from api import service
from api.schemas import BatchRequest, OptimizeRequest, StressRequest
from src.optimization.portfolio import Constraints, compare_strategies, optimize
from src.policies.engine import compare_policies, preset_policies
from src.portfolio.intelligence import GROUPS, concentration, kpis, segments
from src.portfolio.stress import SCENARIOS, Scenario, run_stress

router = APIRouter(tags=["portfolio"])


@router.post("/portfolio")
def portfolio(r: BatchRequest) -> dict:
    out, v = service.run(r.customers, r.assumptions, r.policy)
    if out.empty:
        return {"validation": service.clean(v.summary), "kpis": None}
    pol = preset_policies(service.predictor().meta["thresholds"]).values()
    return service.clean({"kpis": kpis(out), "concentration": concentration(out), "segments": {g: segments(out, g).to_dict("records") for g in GROUPS},
                          "policies": compare_policies(out, pol).to_dict("records"), "validation": v.summary})


@router.post("/optimize")
def optimize_portfolio(r: OptimizeRequest) -> dict:
    out, v = service.run(r.customers, r.assumptions, r.policy)
    c = Constraints(r.budget, r.max_expected_loss, r.max_portfolio_pd, r.max_per_customer, r.max_purpose_share, r.time_limit_s)
    res = optimize(out, c, r.cleared_ids)
    comparison = compare_strategies(out, c, r.cleared_ids, optimized=res)
    chosen = res.pop("chosen")
    return service.clean({**res, "selected_ids": out.loc[chosen, "customer_id"].tolist(), "comparison": comparison.to_dict("records"), "validation": v.summary})


@router.post("/stress-test")
def stress(r: StressRequest) -> dict:
    out, v = service.run(r.customers, r.assumptions, r.policy)
    sc = [Scenario(**s.model_dump()) for s in r.scenarios] if r.scenarios else SCENARIOS
    return service.clean({"scenarios": run_stress(out, service.assumptions(r.assumptions), sc).to_dict("records"), "validation": v.summary,
                          "note": "Hypothetical scenarios, not forecasts."})
