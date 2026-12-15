"""Download buttons. Files are built when the section is opened, from the results on screen."""
from __future__ import annotations

import re

import pandas as pd
import streamlit as st

from src.explainability.shap_engine import scale
from src.features.schema import FEATURE_LABELS
from src.monitoring import drift
from src.policies.engine import compare_policies, preset_policies
from src.portfolio.intelligence import GROUPS, kpis, segments
from src.portfolio.stress import run_stress
from src.reporting import excel, pdf, powerbi

XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def individual(predictor, r: pd.Series, drivers: dict, why: str, a) -> None:
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", str(r["customer_id"]))[:40] or "customer"
    frame = r.to_frame().T.infer_objects().assign(main_drivers="; ".join(
        [f"+ {x['label']}" for x in drivers["increasing"]] + [f"- {x['label']}" for x in drivers["reducing"]]))
    contrib = pd.DataFrame([{"Factor": x["label"], "Value": x["value"], "Effect (log-odds)": x["contribution"]} for x in drivers["increasing"] + drivers["reducing"]])
    c = st.columns(3)
    c[0].download_button("Download PDF", pdf.individual_report(r, drivers, why, a.to_dict(), predictor.meta, FEATURE_LABELS, scale(predictor)[2]),
                         f"assessment_{safe}.pdf", "application/pdf", width="stretch", on_click="ignore", key="dl_ind_pdf")
    c[1].download_button("Download Excel", excel.workbook({"Assessment": excel.results_table(frame), "Key drivers": contrib,
                                                           "Assumptions": pd.DataFrame(a.to_dict().items(), columns=["Assumption", "Value"])}, pdf.LIMITS),
                         f"assessment_{safe}.xlsx", XLSX, width="stretch", on_click="ignore", key="dl_ind_xlsx")
    c[2].download_button("Download CSV", excel.to_csv(frame), f"assessment_{safe}.csv", "text/csv", width="stretch", on_click="ignore", key="dl_ind_csv")


def management(predictor, batch: pd.DataFrame, validation, a, source: str) -> None:
    opt = st.session_state.get("bat_opt")
    policies = compare_policies(batch, preset_policies(predictor.meta["thresholds"]).values())
    stress = run_stress(batch, a)
    dr = drift.detect(batch[batch["predicted_pd"].notna()])
    strat, res = (opt["strategies"], opt["result"]) if opt else (None, None)
    if not opt:
        st.info("Run Portfolio Optimization first if you want its results in these reports.")
    sheets = {"Results": excel.results_table(batch), "Portfolio KPIs": pd.DataFrame(kpis(batch).items(), columns=["Metric", "Value"]),
              **{g: segments(batch, g) for g in GROUPS}, "Policies": policies, "Stress tests": stress, "Drift": dr["table"]}
    if strat is not None:
        sheets["Optimization"] = strat
    if len(validation.invalid):
        sheets["Invalid rows"] = validation.invalid
    c = st.columns(3)
    c[0].download_button("Portfolio report (PDF)", pdf.portfolio_report(batch, validation.summary, validation.column_warnings, a.to_dict(), predictor.meta,
                                                                       policies, strat, res, stress, dr, source),
                         "portfolio_report.pdf", "application/pdf", width="stretch", on_click="ignore", key="dl_pf_pdf")
    c[1].download_button("Full workbook (Excel)", excel.workbook(sheets, pdf.LIMITS), "portfolio_report.xlsx", XLSX, width="stretch", on_click="ignore", key="dl_pf_xlsx")
    tables = powerbi.build_tables(batch, policies, strat, stress, res["chosen"] if res else None)
    c[2].download_button("Power BI tables (ZIP)", powerbi.to_zip(tables), "powerbi_tables.zip", "application/zip", width="stretch", on_click="ignore", key="dl_pf_pbi")
