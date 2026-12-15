"""PDF reports built only from computed results."""
from __future__ import annotations

import io
from datetime import datetime, timezone
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.graphics.charts.barcharts import HorizontalBarChart
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

NAVY, BLUE, LIGHT = colors.HexColor("#071D49"), colors.HexColor("#0969DA"), colors.HexColor("#E8F3FF")
GREY, LINE = colors.HexColor("#475569"), colors.HexColor("#C9DBF0")
RISK = {"Low": colors.HexColor("#16803C"), "Medium": colors.HexColor("#B45309"), "High": colors.HexColor("#DC2626"),
        "Not scored": colors.HexColor("#64748B")}
BODY = ParagraphStyle("b", fontName="Helvetica", fontSize=10, leading=14, textColor=colors.HexColor("#1E293B"))
SMALL = ParagraphStyle("s", parent=BODY, fontSize=8.5, leading=11.5)
CELL = ParagraphStyle("c", parent=BODY, fontSize=9, leading=11.5)
HEAD = ParagraphStyle("hc", parent=CELL, fontName="Helvetica-Bold", textColor=colors.white)
H1 = ParagraphStyle("h1", parent=BODY, fontName="Helvetica-Bold", fontSize=18, leading=23, textColor=NAVY)
H2 = ParagraphStyle("h2", parent=BODY, fontName="Helvetica-Bold", fontSize=12.5, leading=16, textColor=NAVY, spaceBefore=12, spaceAfter=5)

LIMITS = ["The model estimates charge-off risk on US personal loans issued in 2012-2013. It is not validated for other countries or lenders.",
          "It learned only from approved loans, so applicants unlike past approved borrowers are less certain.",
          "Expected loss and profit depend on the assumptions listed here. They are simplified estimates, not regulatory figures.",
          "This is an educational prototype. A qualified person must make any real lending decision."]

usd = lambda v: "n/a" if pd.isna(v) else f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}"  # noqa: E731
pct = lambda v: "n/a" if pd.isna(v) else f"{v:.1%}"  # noqa: E731
P = lambda t, s=CELL: Paragraph(escape(str(t)), s)  # noqa: E731


def table(rows, widths, header=True, align_right=()):
    data = [[P(c, HEAD if header and i == 0 else CELL) for c in r] for i, r in enumerate(rows)]
    for r in data:
        for j in align_right:
            r[j].style = ParagraphStyle("r", parent=r[j].style, alignment=2)
    t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1 if header else 0)
    st = [("LINEBELOW", (0, 0), (-1, -1), .4, LINE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 4),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0754B8")))
    t.setStyle(TableStyle(st))
    return t


def _footer(title):
    def draw(c, doc):
        c.saveState()
        c.setFont("Helvetica", 8)
        c.setFillColor(GREY)
        c.drawString(18 * mm, 10 * mm, f"CreditWise AI  |  {title}  |  Educational decision support prototype")
        c.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
        c.restoreState()
    return draw


def _build(story, title) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm,
                            title=f"CreditWise AI - {title}", author="CreditWise AI")
    doc.build(story, onFirstPage=_footer(title), onLaterPages=_footer(title))
    return buf.getvalue()


def _head(title, sub):
    stamp = datetime.now(timezone.utc).strftime("%d %b %Y, %H:%M UTC")
    return [P(title, H1), P(f"{sub}  |  Generated {stamp}", SMALL), Spacer(1, 8)]


def _kpi_row(items):
    cells = [[P(k, SMALL), Paragraph(f'<font size="13" color="{c.hexval().replace("0x", "#")}"><b>{escape(str(v))}</b></font>', BODY)] for k, v, c in items]
    t = Table([cells], colWidths=[174 * mm / len(items)] * len(items))
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT), ("BOX", (0, 0), (-1, -1), .5, LINE), ("INNERGRID", (0, 0), (-1, -1), .5, colors.white),
                           ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 9), ("LEFTPADDING", (0, 0), (-1, -1), 8)]))
    return t


def _shap_chart(items):
    """Horizontal bars, red raises risk and green lowers it."""
    items = sorted(items, key=lambda x: x["contribution"])
    h = 15 * len(items) + 30
    d, c = Drawing(490, h), HorizontalBarChart()
    c.x, c.y, c.width, c.height = 195, 18, 280, h - 28
    c.data = [[x["contribution"] for x in items]]
    c.categoryAxis.categoryNames = [f"{x['label']}: {x['value']}"[:44] for x in items]
    c.categoryAxis.labels.fontSize = c.valueAxis.labels.fontSize = 8
    c.categoryAxis.labels.fontName = c.valueAxis.labels.fontName = "Helvetica"
    c.categoryAxis.labels.dx, c.categoryAxis.tickLeft = -4, 0
    c.categoryAxis.labelAxisMode = "low"
    c.valueAxis.visibleGrid, c.valueAxis.gridStrokeColor, c.barWidth = True, colors.HexColor("#E2E8F0"), 9
    for i, x in enumerate(items):
        c.bars[(0, i)].fillColor = RISK["High"] if x["contribution"] > 0 else RISK["Low"]
        c.bars[(0, i)].strokeColor = None
    d.add(c)
    return d


def individual_report(row: pd.Series, drivers: dict, explanation: str, assumptions: dict, meta: dict, labels: dict, scale_note: str) -> bytes:
    from src.explainability.shap_engine import value_text
    from src.features.schema import MODEL_INPUTS
    s = _head("Credit Risk Assessment", f"Customer {row['customer_id']}")
    s += [_kpi_row([("Risk category", row["risk_category"], RISK[row["risk_category"]]), ("Default probability", pct(row["predicted_pd"]), NAVY),
                    ("Expected credit loss", usd(row["expected_credit_loss"]), NAVY), ("Expected profit", usd(row["expected_profit"]), NAVY)]), Spacer(1, 8)]
    s += [P("Recommendation", H2), P(row["policy_status"] + (f": {row['policy_reason']}." if row["policy_reason"] else "."), BODY)]
    if drivers:
        s += [P("Why the model gave this estimate", H2), P(explanation, BODY), Spacer(1, 4), _shap_chart(drivers["increasing"] + drivers["reducing"]),
              P(f"SHAP values in {scale_note}. Red raises risk, green lowers it. They describe the model, not causes.", SMALL)]
    s += [P("Customer details", H2)]
    cells = [(labels[c], value_text(c, row[c])) for c in MODEL_INPUTS]
    half = (len(cells) + 1) // 2
    s.append(table([[*cells[i], *(cells[i + half] if i + half < len(cells) else ("", ""))] for i in range(half)], [52, 35, 52, 35], header=False))
    if row.get("imputed"):
        s.append(P(f"Not provided, so training medians were used: {row['imputed']}.", SMALL))
    f = [["Financial estimate", "Amount"], ["Monthly installment", usd(row["installment"])], ["Expected interest income", usd(row["expected_interest_income"])],
         ["Expected credit loss (PD x LGD x EAD)", usd(-row["expected_credit_loss"])], ["Funding cost", usd(-row["funding_cost"])],
         ["Operating cost", usd(-row["operating_cost"])], ["Expected profit over the contract", usd(row["expected_profit"])],
         ["Break-even default probability", pct(row["breakeven_pd"])]]
    s.append(KeepTogether([P("Financial assessment", H2), table(f, [120, 54], align_right=(1,))]))
    q = [["Assumption", "Value"], ["Interest rate", f"{row['interest_rate_pct']:.2f}%"], ["Loss given default", f"{row['lgd']:.1%} of principal"],
         ["Exposure at default", usd(row["ead"])], ["Funding cost", f"{assumptions['funding_cost_pct']:.2f}% a year on the outstanding balance"],
         ["Operating cost", f"{assumptions['operating_cost_pct']:.2f}% of principal"]]
    s.append(KeepTogether([P("Financial assumptions", H2), table(q, [80, 94])]))
    s.append(KeepTogether([P("Model and limitations", H2), P(f"{meta['model_name']}, version {meta['model_version']}, {meta['calibration_method']} calibration.", BODY),
                           *[P("- " + x, SMALL) for x in LIMITS]]))
    return _build(s, "Individual assessment")


def _recommendations(k, pol, strat, stress, drift, summary) -> list[str]:
    """Rules applied to the numbers in this report."""
    out = []
    if k["scored"] and k["expected_profit"] < 0:
        out.append("Funding every application would lose money on these assumptions. Apply a policy or raise pricing on higher-risk loans.")
    if k["manual_review"]:
        out.append(f"Assign reviewers to {k['manual_review']:,} applications before funding. They are excluded from optimization until cleared.")
    if pol is not None and len(pol):
        best = pol.loc[pol["expected_profit"].idxmax()]
        out.append(f"The {best['policy']} policy has the highest expected profit, {usd(best['expected_profit'])}, with an exposure-weighted default "
                   f"probability of {pct(best['exposure_weighted_pd'])}" + ("." if best["within_portfolio_limit"] else ", which is above its own portfolio limit."))
    if strat is not None and len(strat) and strat.iloc[0]["selected"]:
        rest = strat.iloc[1:]
        nxt = rest.loc[rest["expected_profit"].idxmax()]
        gain = strat.iloc[0]["expected_profit"] - nxt["expected_profit"]
        out.append(f"The optimized selection adds {usd(gain)} of expected profit over the next best ordering, {nxt['strategy'].lower()}, under the same limits.")
    if stress is not None and len(stress):
        w = stress.iloc[-1]
        out.append(f"Under {w['scenario'].lower()}, expected profit changes by {usd(w['expected_profit_change'])} to {usd(w['expected_profit'])}. Check that capital can absorb this.")
    if drift is not None and drift["severe"]:
        out.append(drift["recommendation"])
    if summary and summary["invalid_rows"]:
        out.append(f"Correct and resubmit the {summary['invalid_rows']:,} invalid rows.")
    return out or ["No action is indicated by the results in this report."]


def portfolio_report(batch: pd.DataFrame, summary: dict, warnings: list[str], assumptions: dict, meta: dict, policies=None, strategies=None,
                     optimization=None, stress=None, drift=None, source: str = "uploaded file") -> bytes:
    from src.portfolio.intelligence import concentration, kpis, segments
    k, con = kpis(batch), concentration(batch)
    s = _head("Portfolio Management Report", f"{k['customers']:,} proposed applications from {source}")
    s += [P("Executive summary", H2),
          P(f"{k['customers']:,} applications request {usd(k['total_requested'])}. The average predicted default probability is {pct(k['average_pd'])}, or "
            f"{pct(k['exposure_weighted_pd'])} weighted by loan size. Funding all scored applications would carry an expected credit loss of "
            f"{usd(k['expected_credit_loss'])} and an expected profit of {usd(k['expected_profit'])}. {k['eligible']:,} are eligible under the current policy, "
            f"{k['manual_review']:,} need manual review and {k['not_eligible']:,} are not eligible.", BODY), Spacer(1, 6),
          _kpi_row([("Requested", usd(k["total_requested"]), NAVY), ("Exposure-weighted PD", pct(k["exposure_weighted_pd"]), NAVY),
                    ("Expected credit loss", usd(k["expected_credit_loss"]), NAVY), ("Expected profit", usd(k["expected_profit"]), NAVY)])]
    s += [P("Management recommendations", H2)] + [P("- " + x, BODY) for x in _recommendations(k, policies, strategies, stress, drift, summary)]
    r = segments(batch, "Risk category")
    d = Drawing(490, 26 * len(r) + 6)
    top = max(r["customers"].max(), 1)
    for i, x in enumerate(r.itertuples()):
        yy = 26 * (len(r) - 1 - i) + 8
        d.add(String(0, yy + 3, x.segment, fontSize=9, fontName="Helvetica", fillColor=NAVY))
        d.add(Rect(65, yy, 330 * x.customers / top, 14, fillColor=RISK[x.segment], strokeColor=None))
        d.add(String(70 + 330 * x.customers / top, yy + 3, f"{x.customers:,} ({x.customers / len(batch):.0%})", fontSize=9, fontName="Helvetica", fillColor=NAVY))
    s.append(KeepTogether([P("Customer risk distribution", H2), d]))
    for g in ("Loan purpose", "Credit score group", "Income group"):
        t = segments(batch, g)
        if g == "Loan purpose":
            t = t.sort_values("exposure", ascending=False).head(8)
        s.append(KeepTogether([P(f"{g}", H2), table([["Segment", "Customers", "Exposure", "Average PD", "Expected loss", "Expected profit"]] + [
            [x.segment, f"{x.customers:,}", usd(x.exposure), pct(x.average_pd), usd(x.expected_credit_loss), usd(x.expected_profit)] for x in t.itertuples()],
            [44, 22, 28, 24, 28, 28], align_right=(1, 2, 3, 4, 5))]))
    s.append(P(f"Largest purpose: {con['largest_segment']} at {pct(con['largest_share'])} of exposure. Concentration index (HHI) {con['hhi']:.2f}.", SMALL))
    if policies is not None:
        s.append(KeepTogether([P("Lending policy comparison", H2), table([["Policy", "Eligible", "Review", "Exposure", "Weighted PD", "Expected loss", "Expected profit"]] + [
            [x.policy, f"{x.eligible:,}", f"{x.manual_review:,}", usd(x.exposure), pct(x.exposure_weighted_pd), usd(x.expected_credit_loss), usd(x.expected_profit)]
            for x in policies.itertuples()], [32, 20, 20, 28, 22, 26, 26], align_right=(1, 2, 3, 4, 5, 6))]))
    if strategies is not None:
        status = f"Solver: {optimization['status']}, {optimization['runtime_s']:.1f} seconds." if optimization else ""
        s.append(KeepTogether([P("Portfolio optimization", H2), P(status, SMALL), table([["Strategy", "Loans", "Capital used", "Weighted PD", "Expected loss", "Expected profit"]] + [
            [x.strategy, f"{x.selected:,}", usd(x.capital_allocated), pct(x.portfolio_pd), usd(x.expected_credit_loss), usd(x.expected_profit)]
            for x in strategies.itertuples()], [52, 18, 28, 22, 27, 27], align_right=(1, 2, 3, 4, 5))]))
    if stress is not None:
        s.append(KeepTogether([P("Stress testing", H2), P("Hypothetical settings applied to all scored applications. Not a forecast.", SMALL),
                               table([["Scenario", "Weighted PD", "Expected loss", "Change", "Expected profit", "Change"]] + [
                                   [x.scenario, pct(x.exposure_weighted_pd), usd(x.expected_credit_loss), usd(x.expected_credit_loss_change), usd(x.expected_profit),
                                    usd(x.expected_profit_change)] for x in stress.itertuples()], [42, 24, 27, 27, 27, 27], align_right=(1, 2, 3, 4, 5))]))
    notes = [f"{summary['valid_rows']:,} of {summary['rows']:,} rows were processed and {summary['invalid_rows']:,} were invalid.",
             f"{summary['rows_with_imputed_values']:,} rows had optional values filled from training medians.",
             f"{summary['rows_missing_critical']:,} rows lacked a critical value and were not scored.", *warnings, *((drift or {}).get("alerts", []))]
    if drift is not None:
        notes.append(f"Input drift: {drift['severe']} severe and {drift['moderate']} moderate shifts. {drift['recommendation']}")
    s.append(KeepTogether([P("Data quality", H2), *[P("- " + x, SMALL) for x in notes]]))
    s.append(KeepTogether([P("Assumptions and limitations", H2),
                           P(f"LGD {assumptions['lgd_36_pct']:.1f}% (36 months) and {assumptions['lgd_60_pct']:.1f}% (60 months), funding {assumptions['funding_cost_pct']:.2f}%, "
                             f"operating cost {assumptions['operating_cost_pct']:.2f}%, default interest rate {assumptions['interest_rate_pct']:.2f}% where the file has none. "
                             f"Model {meta['model_name']}, version {meta['model_version']}.", SMALL), *[P("- " + x, SMALL) for x in LIMITS]]))
    return _build(s, "Portfolio report")
