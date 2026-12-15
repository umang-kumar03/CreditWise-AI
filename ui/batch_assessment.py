"""CSV upload, column mapping, validation and customer-level results."""
from __future__ import annotations

import hashlib
import io

import pandas as pd
import streamlit as st

from src.explainability.shap_engine import driver_summary
from src.features.schema import FIELDS, MODEL_INPUTS
from src.inference.assessment import add_finance, add_policy, score
from src.inference.mapping import TARGETS, apply_mapping, missing_required, suggest_mapping
from src.inference.predictor import Predictor
from src.inference.validation import validate
from src.policies.engine import STATUSES
from src.reporting import excel
from src.utils.config import DATA, load_config
from ui import monitoring, optimization, policies, portfolio, reports, state
from ui.components import card_title, lazy, section, tiles

SAMPLES = {"10 customers (synthetic)": "synthetic_10_customers.csv", "100 customers (synthetic)": "synthetic_100_customers.csv",
           "1,000 customers (synthetic)": "synthetic_1000_customers.csv", "10,000 customers (synthetic)": "synthetic_10000_customers.csv",
           "100 customers, other column names (synthetic)": "synthetic_100_other_column_names.csv",
           "25 customers with errors (synthetic)": "synthetic_25_with_errors.csv"}
LABELS = {"customer_id": "Customer ID", "int_rate": "Interest Rate (%)", **{n: f.label for n, f in FIELDS.items()}}


@st.cache_data(show_spinner=False)
def _sample_bytes(name: str) -> bytes:      # public demo files only, so a shared cache is safe
    return (DATA / "samples" / name).read_bytes()


def read_csv(data: bytes) -> pd.DataFrame:
    """Parse as text so the schema layer decides types. Raises ValueError with a plain message."""
    limit = load_config()["app"]["max_rows"]
    text = None
    for enc in ("utf-8-sig", "cp1252"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None or "\x00" in text:
        raise ValueError("This file uses an unsupported text encoding. Save it as UTF-8 CSV.")
    header = text.lstrip().split("\n", 1)[0]
    sep = max(",;\t|", key=header.count)
    if not header.count(sep):
        raise ValueError("This file has only one column, or it is not a CSV. It needs a header row and one row per customer.")
    try:
        d = pd.read_csv(io.StringIO(text), sep=sep, dtype="string", nrows=limit + 1, skipinitialspace=True)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as e:
        raise ValueError("This file could not be read as a CSV. Check that every row has the same number of columns.") from e
    if d.empty or d.shape[1] < 2:
        raise ValueError("This file has no customer rows.")
    if len(d) > limit:
        raise ValueError(f"This file has more than {limit:,} rows. Split it into smaller files.")
    return d


def _store(name: str, data: bytes, demo: bool) -> None:
    fid = hashlib.sha256(name.encode() + data).hexdigest()
    if st.session_state.get("bat_file", {}).get("id") == fid:
        return
    state.clear_batch_results()
    try:
        st.session_state["bat_file"] = {"id": fid, "name": name, "df": read_csv(data), "demo": demo}
    except ValueError as e:
        state.clear("bat_file")
        st.error(str(e))


def _upload_changed(key: str) -> None:
    if st.session_state.get(key) is None:
        state.clear_batch_results()
        state.clear("bat_file")


def render(predictor: Predictor | None, unavailable: str | None) -> None:
    with st.container(key="card_upload"):
        card_title("upload", "Assess Multiple Customers", "Upload a CSV with one row per customer. Default probability is calculated for you.")
        left, right = st.columns([1.5, 1], gap="large")
        with left:
            key = f"bat_upload_{st.session_state.get('bat_nonce', 0)}"
            up = st.file_uploader("Customer CSV", type=["csv"], key=key, on_change=_upload_changed, args=(key,),
                                  help="Up to 50,000 rows. The file stays in your session and is not saved.")
            if up is not None:
                _store(up.name, up.getvalue(), False)
        with right:
            pick = st.selectbox("Or try a demo dataset", list(SAMPLES), index=2, key="k_bat_sample", persist_state="session")
            b = st.columns(2)
            if b[0].button("Use demo data", width="stretch", key="btn_demo"):
                state.remove_file()
                _store(SAMPLES[pick], _sample_bytes(SAMPLES[pick]), True)
                st.rerun()
            b[1].download_button("Download sample", _sample_bytes(SAMPLES[pick]), SAMPLES[pick], "text/csv", width="stretch", on_click="ignore", key="dl_sample")
            st.download_button("Download CSV template", (DATA / "templates" / "customer_template.csv").read_bytes(), "customer_template.csv", "text/csv",
                               width="stretch", on_click="ignore", key="dl_template")
        st.caption("This is a public demo. Do not upload real or confidential customer data.")
        if predictor is None:
            st.error(f"Prediction is switched off. {unavailable}")
            return
        f = st.session_state.get("bat_file")
        if not f:
            return
        c = st.columns([4, 1], vertical_alignment="center")
        c[0].markdown(f"**Current file:** {f['name'].replace('_', chr(92) + '_')}, {len(f['df']):,} rows" + (" (demo data)" if f["demo"] else ""))
        c[1].button("Remove file", icon=":material/delete:", on_click=state.remove_file, width="stretch", key="btn_remove")
        mapped, signature = _mapping(f)
        if mapped is None:
            return
        v = validate(mapped, predictor.meta["domain"])
        _validation(v)
        with st.expander("Financial Assumptions and Lending Policy"):
            assumptions, policy = state.finance_panel("bat", predictor.meta["thresholds"], show_rate=True)
        _, mid, _ = st.columns([1.15, 1.4, 1.15])
        with mid, st.container(key="primary_analyze"):
            go = st.button("Analyze Customers", icon=":material/auto_awesome:", type="primary", width="stretch", disabled=len(v.valid) == 0, key="btn_analyze")
    if go:
        with st.status(f"Scoring {len(v.valid):,} customers", expanded=False) as s:
            scored = score(predictor, v.valid)
            ok = scored["predicted_pd"].notna()
            s.update(label="Explaining the predictions")
            scored["main_drivers"] = ""
            scored.loc[ok, "main_drivers"] = driver_summary(predictor, scored.loc[ok, MODEL_INPUTS])
            s.update(label=f"Scored {int(ok.sum()):,} customers", state="complete")
        state.clear(*state.BATCH_RESULT_KEYS)
        st.session_state.update(bat_scored=scored, bat_validation=v, bat_signature=signature)
    if "bat_scored" not in st.session_state:
        return
    if st.session_state["bat_signature"] != signature:
        st.info("The column mapping changed after the last analysis. Select Analyze Customers to update the results.")
        return
    _results(predictor, assumptions, policy, f)


def _mapping(f: dict) -> tuple[pd.DataFrame | None, tuple]:
    """Show the suggested mapping. Uncertain matches must be confirmed before anything runs.

    Also returns a signature of the file and mapping, so results from an older mapping are never shown."""
    df, sug = f["df"], suggest_mapping(f["df"].columns)
    sure = {s.source: s.target for s in sug if s.status == "matched"}
    ask = [s for s in sug if s.status == "confirm"]
    ignored = [s.source for s in sug if s.status == "ignored"]
    mapping = dict(sure)
    with st.expander(f"Column Mapping: {len(sure)} matched, {len(ask)} to confirm, {len(ignored)} ignored", expanded=bool(ask)):
        confirmed = True
        if ask:
            st.markdown("**Confirm these matches**")
            cols = st.columns(3, gap="medium")
            for i, s in enumerate(ask):
                opts = [None, *TARGETS]
                mapping[s.source] = cols[i % 3].selectbox(f"{s.source}", opts, index=opts.index(s.target), format_func=lambda t: "Do not use" if t is None else LABELS[t],
                                                          key=f"k_map_{f['id'][:8]}_{i}", persist_state="session", help=s.note)
            confirmed = st.checkbox("I have checked these matches, including their units", key=f"k_map_{f['id'][:8]}_ok", persist_state="session")
        monthly = False
        inc = next((k for k, t in mapping.items() if t == "annual_inc"), None)
        if inc:
            monthly = st.checkbox(f"{inc} holds monthly income. Multiply it by 12", key=f"k_map_{f['id'][:8]}_m", persist_state="session")
        st.dataframe(pd.DataFrame([{"Your column": k, "Used as": LABELS[t]} for k, t in mapping.items() if t] + [{"Your column": k, "Used as": "Ignored"} for k in ignored]),
                     hide_index=True, height=210, key="map_table")
    miss = missing_required(mapping)
    if miss["critical"]:
        st.error("Required columns are missing: " + ", ".join(LABELS[c].replace("$", "USD") for c in miss["critical"]) + ". Add them or correct the mapping.")
        return None, ()
    if miss["imputable"]:
        st.warning("These optional columns are missing, so training medians will be used: " + ", ".join(LABELS[c].replace("$", "USD") for c in miss["imputable"])
                   + ". Applicants with more than two filled values go to manual review.")
    if not confirmed:
        st.info("Confirm the column matches above to continue.")
        return None, ()
    try:
        return apply_mapping(df, mapping, monthly), (f["id"], tuple(sorted(mapping.items())), monthly)
    except ValueError as e:
        st.error(str(e).replace("annual_inc", "Annual Income").replace("_", " "))
        return None, ()


def _validation(v) -> None:
    s = v.summary
    section("Data Validation Summary")
    tiles([("Rows", f"{s['rows']:,}"), ("Ready to score", f"{s['valid_rows'] - s['rows_missing_critical']:,}"),
           ("Missing critical values", f"{s['rows_missing_critical']:,}", "Will ask for more information"), ("Invalid rows", f"{s['invalid_rows']:,}", "Excluded")])
    for w in v.column_warnings:
        st.warning(w)
    if s["rows_with_imputed_values"] or s["rows_outside_domain"]:
        st.caption(f"{s['rows_with_imputed_values']:,} rows have optional values filled from training medians. {s['rows_outside_domain']:,} rows are outside the range the model supports.")
    if len(v.invalid):
        with st.expander(f"Invalid rows ({len(v.invalid):,})"):
            st.dataframe(v.invalid, hide_index=True, key="invalid_table")
            st.download_button("Download invalid rows", excel.safe_cells(v.invalid).to_csv(index=False), "invalid_rows.csv", "text/csv", on_click="ignore", key="dl_invalid")


def _results(predictor, a, policy, f) -> None:
    batch = add_policy(add_finance(st.session_state["bat_scored"], a), policy)
    opt = optimization.current(batch, a, policy)
    batch["portfolio_status"] = "Not run" if opt is None else pd.Series(opt["result"]["chosen"], index=batch.index).map({True: "Selected", False: "Not selected"})
    v = st.session_state["bat_validation"]
    with st.container(key="card_batch"):
        section("Portfolio Summary")
        portfolio.summary(batch, policy)
        section("Customer Results")
        c = st.columns([1.3, 1, 1.4], gap="medium")
        q = c[0].text_input("Search customer ID", key="k_bat_search", persist_state="session", placeholder="For example SYN-00012")
        risk = c[1].multiselect("Risk category", ["Low", "Medium", "High", "Not scored"], key="k_bat_risk", persist_state="session")
        stat = c[2].multiselect("Policy recommendation", STATUSES, key="k_bat_status", persist_state="session")
        t = batch
        if q:
            t = t[t["customer_id"].str.contains(q.strip(), case=False, regex=False)]
        if risk:
            t = t[t["risk_category"].isin(risk)]
        if stat:
            t = t[t["policy_status"].isin(stat)]
        n = st.column_config.NumberColumn
        order = ["customer_id", "loan_amnt", "predicted_pd", "risk_category", "expected_credit_loss", "expected_profit", "policy_status", "policy_reason",
                 "main_drivers", "portfolio_status", "model_version"]
        st.dataframe(t[order], hide_index=True, height=380, key="results_table", column_config={
            "customer_id": "Customer ID", "loan_amnt": n("Loan", format="$%,.0f"), "risk_category": "Risk",
            "predicted_pd": st.column_config.ProgressColumn("Default probability", min_value=0, max_value=1, format="percent"),
            "expected_credit_loss": n("Expected loss", format="$%,.0f"), "expected_profit": n("Expected profit", format="$%,.0f"),
            "policy_status": "Policy recommendation", "policy_reason": "Reason", "main_drivers": "Main risk factors", "portfolio_status": "Portfolio", "model_version": "Model"})
        st.caption(f"Showing {len(t):,} of {len(batch):,} customers. Select a column heading to sort.")
        c = st.columns(3)
        c[0].download_button("Download results (CSV)", excel.to_csv(t), "credit_risk_results.csv", "text/csv", width="stretch", on_click="ignore", key="dl_res_csv")
        c[1].download_button("Download results (Excel)", lambda: excel.workbook({"Results": excel.results_table(t)}, ["Results as filtered on screen"]),
                             "credit_risk_results.xlsx", reports.XLSX, width="stretch", on_click="ignore", key="dl_res_xlsx")
        c[2].button("Clear results", on_click=state.clear_batch_results, width="stretch", key="btn_clear_batch")
    section("Advanced Portfolio Analysis")
    parts = [("Portfolio Intelligence", "pf_intel", lambda: portfolio.render(batch)),
             ("Lending Policy Simulator", "pf_policy", lambda: policies.render(predictor, batch)),
             ("Portfolio Optimization", "pf_opt", lambda: optimization.render(batch, a, policy)),
             ("Basic Economic Stress Testing", "pf_stress", lambda: portfolio.stress(batch, a)),
             ("Traditional vs ML Lending Comparison", "pf_compare", lambda: policies.traditional(batch, a, policy)),
             ("Data Drift Detection", "pf_drift", lambda: monitoring.drift_section(batch)),
             ("Management Reports", "pf_reports", lambda: reports.management(predictor, batch, v, a, f["name"]))]
    for label, key, fn in parts:
        if (e := lazy(label, key)).open:
            with e:
                fn()
