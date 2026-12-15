# Implementation status and completion report

> Archived baseline from the supplied project. See [current verification and limitations](VERIFICATION.md) for independent checks, data access and release status.

15 December 2026

## Summary

| | |
|---|---|
| Dataset downloaded from Kaggle | **No.** The build environment could not reach Kaggle |
| Genuine Lending Club data used | **Yes**, rebuilt from public extracts of the required file and cross-checked |
| Dataset version | Loans issued 2007-06 to 2018-12, payments to 2019-03 |
| Raw dimensions | 2,260,701 rows. 20 columns for every loan, seven more joined for resolved 2012 to 2016 loans, and all 151 for a 115,000-loan sample |
| Eligible modeling records | 642,073 |
| Training, validation, calibration, test | 106,728, 37,565, 43,858, 30,818 |
| Later evaluation window | 423,104 |
| Models trained | 6 of 6 |
| Selected | CatBoost, sigmoid calibration, version `catboost-20261215.1357` |
| Test ROC-AUC, PR-AUC, KS | 0.6767, 0.2773, 0.2592 |
| Test Brier, log loss, calibration error | 0.1286, 0.4167, 0.0052 |
| Tests | 139 passed with raw data. 137 passed and 2 skipped from the ZIP. 0 failed |
| Model files | 87 KB |
| Synthetic data in training | None |

Training used 106,728 loans, not 500,000. Only loans from mature vintages qualify, and the windows after training are needed for validation, calibration and testing.

## Implemented and tested

Data preparation, SQL (15 queries), EDA, leakage checks, feature engineering, time-ordered split, six tuned models, class imbalance study, calibration, weighted selection, single and batch assessment, column mapping, validation, PD, risk categories, expected loss and profit, SHAP, what-if, interest rate scenarios, portfolio analysis, policy simulator, optimization, stress tests, comparison with traditional rules, drift, outcome evaluation, subgroup checks, manual review, experiment history, PDF, Excel and CSV reports, Power BI tables, FastAPI, the single-page app, seven notebooks and packaging.

## Implemented but unverified

| Item | Why |
|---|---|
| Kaggle download | No access. The code that reads the original format was tested on a real 151-column sample |
| Colab notebook | Not run in Colab. Its scripts were run here |
| Docker files | No Docker service here |
| GitHub Actions and Streamlit Community Cloud | Need your accounts. The app was tested with the deployment packages in a clean environment |
| DAX measures | Not run in Power BI |
| MySQL examples | Not run on MySQL |

## Partly implemented

| Item | What is missing |
|---|---|
| Fairness | Protected characteristics are not in the data, so only income, employment, housing and term groups are checked |
| Power BI | Tables, measures and steps, but no `.pbix` file |
| Automatic unit checks | Warns about fractions and monthly income. It cannot detect every wrong unit or currency |

## Blocked

- Opening and hashing the original Kaggle file.

## Changes from the brief

- The optimizer uses HiGHS through SciPy instead of PuLP. It is already installed with the app and needs no separate program.
- Batch results include main risk factors for every row, not only a subset.
- The main form shows debt-to-income and credit score instead of the image's existing debt and credit history. See UI_DESIGN_GUIDE.md.

## Deployment readiness

Ready for Codex to publish. Next steps are in [CODEX_HANDOFF.md](CODEX_HANDOFF.md).
