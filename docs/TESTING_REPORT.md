# Testing report

> Archived baseline from the supplied project. See [current verification and limitations](VERIFICATION.md) for independent checks, data access and release status.

Run on Python 3.13, Linux, 2 CPU cores, 15 December 2026.

| Where | Passed | Skipped | Failed |
|---|---|---|---|
| Development folder, raw data present | 139 | 0 | 0 |
| Fresh virtual environment, files from the ZIP | 137 | 2 | 0 |

The two skipped tests need the historical loans, which are not shipped. `ruff check .` reports no problems.

## Coverage by file

| File | Covers |
|---|---|
| `test_data_and_features.py` | Reading the original file format, cohort rules, leakage blocks, time-ordered splits, sampling, parsing, preprocessing fitted on training only, missing and unseen values, all SQL files |
| `test_model.py` | Artifact loading, missing and altered model files, probability bounds, monotone behavior, calibration, SHAP adds up and matches the `shap` package, metrics by hand, experiment log |
| `test_finance_and_policy.py` | Every formula, what-if, policies, all five statuses, stress tests |
| `test_optimization.py` | Brute-force comparison, every limit, no candidates, infeasible and timeout messages |
| `test_batch_monitoring_reports.py` | Column mapping, bad files, 10,000 rows, drift, real outcomes, PDF, Excel and Power BI contents |
| `test_api.py` | Every endpoint, validation, size limit, missing model, same answer as the form and CSV |
| `test_app.py` | Startup, every section, session state, resets, file replacement, mode and session isolation |

## Checks outside pytest

| Check | Result |
|---|---|
| Saved model recomputed on all validation, test and later loans | All 18 metrics match the reported values |
| App with deployment packages only, every section open | No errors |
| Real browser: upload, replace and remove a CSV, five downloads | Worked |
| Real API server: health and predict | Worked |
| Desktop 1536 px and mobile 390 px | No sideways scrolling |
| Full pipeline on a real file in the original 151-column format (115,000 loans, quick mode) | Completed. Logistic Regression won on that smaller sample |
| Notebooks 1 to 7 | Ran without errors |

## Bugs the tests and checks found, now fixed

- Opening a section cleared the batch results.
- Files with one column, or empty files, crashed or were misread.
- "Monthly_Income" was ignored instead of asking for confirmation.
- The Reset button did not appear until the second click.
- Building artifacts failed on small samples.

## Not tested

- The original Kaggle download, Google Colab, the Docker build, GitHub Actions, Streamlit Community Cloud, Power BI Desktop, MySQL, Windows and macOS.
- Many users at once.
