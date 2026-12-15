"""Write the CSV template and the synthetic demonstration datasets."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data.samples import COLUMNS, generate  # noqa: E402
from src.features.schema import INPUT_FIELDS  # noqa: E402
from src.utils.config import DATA  # noqa: E402


def main():
    out = DATA / "samples"
    out.mkdir(parents=True, exist_ok=True)
    for n, seed in ((10, 7), (100, 11), (1000, 13), (10000, 17)):
        generate(n, seed).to_csv(out / f"synthetic_{n}_customers.csv", index=False)
    other = generate(100, 23).rename(columns={
        "customer_id": "Client_ID", "annual_inc": "Yearly_Income", "loan_amnt": "Requested_Amount", "emp_length": "Job_Experience",
        "fico_score": "Credit_Score", "dti": "Debt_To_Income_Ratio", "term": "Loan_Duration", "home_ownership": "Housing_Status",
        "purpose": "Loan_Reason", "int_rate": "Interest_Rate", "revol_util": "Credit_Utilization"})
    other.insert(1, "Branch_Code", "B-01")
    other.to_csv(out / "synthetic_100_other_column_names.csv", index=False)
    bad = generate(25, 29).astype(object)
    bad.loc[2, "annual_inc"], bad.loc[4, "fico_score"], bad.loc[6, "loan_amnt"] = -5000, 950, "ten thousand"
    bad.loc[8, "customer_id"], bad.loc[10, "dti"], bad.loc[12, "term"] = bad.loc[0, "customer_id"], np.nan, 48
    bad.loc[14, "purpose"], bad.loc[16, "fico_score"] = "yacht", 610
    bad.to_csv(out / "synthetic_25_with_errors.csv", index=False)
    t = DATA / "templates"
    t.mkdir(parents=True, exist_ok=True)
    ex = {f.name: f.default for f in INPUT_FIELDS} | {"customer_id": "EXAMPLE-1", "int_rate": 11.5}
    pd.DataFrame([ex])[COLUMNS].to_csv(t / "customer_template.csv", index=False)
    pd.DataFrame([{"customer_id": "EXAMPLE-1", "actual_outcome": "Fully Paid", "outcome_date": "2026-12-31",
                   "evaluation_horizon_months": 36, "realized_recovery_usd": ""}]).to_csv(t / "outcomes_template.csv", index=False)
    print("Samples and templates written")


if __name__ == "__main__":
    main()
