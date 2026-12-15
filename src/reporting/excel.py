"""Excel and CSV exports."""
from __future__ import annotations

import io

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

RESULT_COLUMNS = {
    "customer_id": "Customer ID", "loan_amnt": "Requested loan ($)", "predicted_pd": "Default probability",
    "risk_category": "Risk category", "expected_credit_loss": "Expected credit loss ($)",
    "expected_profit": "Expected profit ($)", "installment": "Monthly installment ($)", "interest_rate_pct": "Interest rate (%)",
    "policy_status": "Policy recommendation", "policy_reason": "Reason", "main_drivers": "Main risk factors",
    "portfolio_status": "Portfolio selection", "imputed": "Values filled from training medians", "model_version": "Model version"}


def safe_cells(d: pd.DataFrame) -> pd.DataFrame:
    """Stop uploaded text from running as a spreadsheet formula."""
    out = d.copy()
    for c in out.columns:
        if not pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c].map(lambda v: "'" + v if isinstance(v, str) and v[:1] in "=+-@\t\r" and c != "Main risk factors" else v)  # noqa: B023
    return out


def results_table(batch: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in RESULT_COLUMNS if c in batch]
    return safe_cells(batch[cols].rename(columns=RESULT_COLUMNS))


def _fmt(name: str) -> str | None:
    n = name.lower()
    if "($)" in n or any(k in n for k in ("exposure", "loss", "profit", "capital", "income", "cost", "requested")) and "pct" not in n and "rate" not in n:
        return "#,##0"
    if "probability" in n or n.endswith("_pd") or "pd" in n.split("_") or "share" in n or "utilis" in n:
        return "0.0%"
    return None


def workbook(sheets: dict[str, pd.DataFrame], notes: list[str]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        pd.DataFrame({"CreditWise AI": notes}).to_excel(w, sheet_name="About", index=False)
        for name, d in sheets.items():
            safe_cells(d).to_excel(w, sheet_name=name[:31], index=False)
        for ws in w.book.worksheets:
            for cell in ws[1]:
                cell.font, cell.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="0754B8")
                cell.alignment = Alignment(wrap_text=True, vertical="center")
            ws.freeze_panes = "A2"
            for i, col in enumerate(ws.iter_cols(min_row=1, max_row=min(ws.max_row, 60)), 1):
                longest = max((len(str(c.value)) for c in col if c.value is not None), default=8)
                ws.column_dimensions[get_column_letter(i)].width = 110 if ws.title == "About" else min(max(longest + 2, 11), 44)
                f = _fmt(str(col[0].value))
                if f:
                    for (c,) in ws.iter_rows(min_row=2, min_col=i, max_col=i):
                        if isinstance(c.value, float) or f == "#,##0":
                            c.number_format = f
            if ws.title != "About" and ws.max_row > 1:
                ws.auto_filter.ref = ws.dimensions
    return buf.getvalue()


def to_csv(batch: pd.DataFrame) -> bytes:
    return results_table(batch).to_csv(index=False).encode("utf-8")
