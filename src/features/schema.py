"""The one authoritative feature schema.

Training, the Streamlit form, CSV templates, batch scoring, What-If analysis, the API and
drift monitoring all import from here, so the model can never be served features that differ
from the ones it was trained on.
"""
from __future__ import annotations

from dataclasses import dataclass, field

HOME_OWNERSHIP = ["MORTGAGE", "RENT", "OWN", "OTHER"]
PURPOSES = ["debt_consolidation", "credit_card", "home_improvement", "other", "major_purchase",
            "small_business", "car", "medical", "moving", "vacation", "house", "wedding",
            "renewable_energy"]


@dataclass(frozen=True)
class InputField:
    """One value the user supplies. `lo`/`hi` are hard validity limits, not domain limits."""
    name: str
    label: str
    kind: str                       # "number" | "integer" | "category"
    unit: str = ""
    lo: float | None = None
    hi: float | None = None
    default: float | str | None = None
    step: float = 1
    critical: bool = False          # cannot be imputed: the decision needs the real value
    categories: tuple = ()
    description: str = ""
    aliases: tuple = field(default_factory=tuple)


INPUT_FIELDS: list[InputField] = [
    InputField("annual_inc", "Annual Income ($)", "number", "USD / year", 1, 1e8, 75000.0, 1000, True,
               description="Self-reported gross annual income at application",
               aliases=("annual_income", "yearly_income", "salary", "annual_salary", "income", "gross_income",
                        "income_per_year", "applicant_income", "gross_annual_income")),
    InputField("loan_amnt", "Loan Amount ($)", "number", "USD", 1, 1e7, 20000.0, 500, True,
               description="Requested principal",
               aliases=("loan_amount", "requested_amount", "amount", "principal", "amount_requested",
                        "requested_loan_amount", "loan_size", "credit_amount")),
    InputField("term", "Loan Term (Months)", "integer", "months", 1, 480, 36, 24, True,
               description="Contract length. The model supports 36 and 60 months",
               aliases=("loan_term", "tenure", "duration", "loan_duration", "term_months", "loan_tenure",
                        "repayment_period")),
    InputField("fico_score", "Credit Score (FICO)", "integer", "points", 300, 850, 700, 1, True,
               description="FICO score at application. Training used the midpoint of the 5-point reported band",
               aliases=("fico", "credit_score", "fico_avg", "fico_range_low", "fico_low", "score")),
    InputField("dti", "Debt-to-Income Ratio (%)", "number", "%", 0, 999, 18.0, 0.5, True,
               description="Monthly debt payments, excluding mortgage and this loan, over monthly income",
               aliases=("debt_to_income", "debt_to_income_ratio", "dti_ratio", "debt_income_ratio", "dti_percent")),
    InputField("delinq_2yrs", "Number of Delinquencies", "integer", "count, last 2 years", 0, 100, 0, 1,
               description="30+ day past-due incidents in the last two years",
               aliases=("delinquencies", "past_delinquencies", "previous_delinquencies", "num_delinquencies",
                        "late_payments")),
    InputField("emp_length", "Employment Length (Years)", "integer", "years, 10 = 10 or more", 0, 60, 6, 1,
               description="Years in current employment, capped at 10. 0 means under one year",
               aliases=("employment_length", "job_experience", "employment_experience", "years_employed",
                        "work_experience", "employment_years", "experience")),
    InputField("credit_history_months", "Credit History (Months)", "integer", "months", 0, 1000, 180, 6,
               description="Months between the earliest credit line and the application",
               aliases=("credit_history", "credit_history_length", "credit_age_months", "months_of_credit_history")),
    InputField("home_ownership", "Home Ownership", "category", default="RENT", categories=tuple(HOME_OWNERSHIP),
               description="Housing status reported by the applicant",
               aliases=("housing", "residence_type", "home_owner", "housing_status", "home_status")),
    InputField("purpose", "Loan Purpose", "category", default="debt_consolidation", categories=tuple(PURPOSES),
               description="Stated reason for borrowing",
               aliases=("loan_purpose", "reason", "loan_reason", "use_of_funds")),
    InputField("revol_bal", "Revolving Balance ($)", "number", "USD", 0, 1e8, 12000.0, 500,
               description="Total revolving credit balance",
               aliases=("revolving_balance", "credit_card_balance", "revolving_credit_balance")),
    InputField("revol_util", "Credit Utilization (%)", "number", "%", 0, 400, 50.0, 1,
               description="Revolving balance over revolving limit",
               aliases=("credit_utilization", "utilization", "revolving_utilization", "credit_utilisation", "utilisation",
                        "utilization_rate")),
    InputField("open_acc", "Open Credit Accounts", "integer", "count", 0, 200, 10, 1,
               description="Open credit lines",
               aliases=("open_accounts", "open_credit_accounts", "open_credit_lines", "active_accounts")),
    InputField("total_acc", "Total Credit Accounts", "integer", "count", 0, 300, 24, 1,
               description="Credit lines ever opened",
               aliases=("total_accounts", "total_credit_accounts", "total_credit_lines")),
    InputField("inq_last_6mths", "Credit Inquiries (6 Months)", "integer", "count", 0, 60, 0, 1,
               description="Hard inquiries in the last six months",
               aliases=("inquiries", "recent_inquiries", "credit_inquiries", "inquiries_last_6_months",
                        "recent_credit_inquiries")),
    InputField("mort_acc", "Mortgage Accounts", "integer", "count", 0, 60, 1, 1,
               description="Mortgage accounts",
               aliases=("mortgage_accounts", "mortgages", "num_mortgages")),
    InputField("pub_rec", "Derogatory Public Records", "integer", "count", 0, 100, 0, 1,
               description="Derogatory public records",
               aliases=("public_records", "derogatory_records", "derogatory_marks", "derogatory_public_records")),
]

FIELDS = {f.name: f for f in INPUT_FIELDS}
MODEL_INPUTS = [f.name for f in INPUT_FIELDS]
CRITICAL_INPUTS = [f.name for f in INPUT_FIELDS if f.critical]
CATEGORICAL = ["home_ownership", "purpose"]
PRIMARY_FORM_FIELDS = ["annual_inc", "loan_amnt", "term", "fico_score", "dti", "delinq_2yrs", "emp_length"]

ENGINEERED = ["loan_to_income", "principal_to_income", "revol_bal_to_income"]
NUMERIC_FEATURES = [f for f in MODEL_INPUTS if f not in CATEGORICAL] + ENGINEERED
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL

FEATURE_LABELS = {**{f.name: f.label.split(" (")[0] for f in INPUT_FIELDS},
                  "loan_to_income": "Loan-to-Income Ratio",
                  "principal_to_income": "Monthly Repayment Burden",
                  "revol_bal_to_income": "Revolving Debt-to-Income"}

# Direction a tree model may move risk when the feature rises (+1 up, -1 down, 0 free).
MONOTONE = {"annual_inc": -1, "loan_amnt": 1, "term": 1, "fico_score": -1, "dti": 1, "delinq_2yrs": 1,
            "credit_history_months": -1, "revol_util": 1, "inq_last_6mths": 1, "mort_acc": -1, "pub_rec": 1,
            "loan_to_income": 1, "principal_to_income": 1}

SUPPORTED_TERMS = (36, 60)

# Columns that are only known after origination, or that encode the lender's own decision.
LEAKAGE_BLACKLIST = frozenset("""
loan_status total_pymnt total_pymnt_inv total_rec_prncp total_rec_int total_rec_late_fee recoveries
collection_recovery_fee last_pymnt_d last_pymnt_amnt next_pymnt_d out_prncp out_prncp_inv last_fico_range_high
last_fico_range_low last_credit_pull_d pymnt_plan debt_settlement_flag debt_settlement_flag_date settlement_status
settlement_date settlement_amount settlement_percentage settlement_term hardship_flag hardship_type hardship_reason
hardship_status deferral_term hardship_amount hardship_start_date hardship_end_date payment_plan_start_date
hardship_length hardship_dpd hardship_loan_status orig_projected_additional_accrued_interest
hardship_payoff_balance_amount hardship_last_payment_amount default charged_off target
""".split())
LENDER_DECISION_COLUMNS = frozenset(["grade", "sub_grade", "int_rate", "installment", "funded_amnt",
                                     "funded_amnt_inv", "initial_list_status", "verification_status"])
IDENTIFIERS = frozenset(["id", "member_id", "customer_id", "url", "issue_d", "emp_title", "title", "zip_code", "desc"])


def assert_no_leakage(columns) -> None:
    bad = set(columns) & (LEAKAGE_BLACKLIST | LENDER_DECISION_COLUMNS | IDENTIFIERS)
    if bad:
        raise ValueError(f"Columns not allowed as model features: {sorted(bad)}")


assert_no_leakage(MODEL_FEATURES)
