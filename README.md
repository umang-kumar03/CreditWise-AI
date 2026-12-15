# CreditWise AI

**Educational US credit risk and loan portfolio analysis in USD.**

[GitHub repository](https://github.com/umang-kumar03/CreditWise-AI) · [Verification report](docs/VERIFICATION.md)

**Provisional release.** The included CatBoost model uses reconstructed Lending Club extracts. Its manifest records 106,728 training loans. Original Kaggle verification and retraining are pending. The full-cohort results below come from the supplied artifacts. No public Streamlit deployment has been verified.

![Individual assessment](assets/screenshots/02_individual_result.png)

CreditWise AI estimates the probability that a personal loan will be charged off. It then answers the questions a lender asks next: what is the expected loss, is the loan profitable, does it fit the lending policy, why is it risky, and which loans should a limited budget fund?

> Educational prototype. It uses historical US loans, is not validated for any real lender or for Indian borrowers, and has no regulatory approval. Do not upload real customer data to a public demo.

## Results at a glance

| | |
|---|---|
| Modeling cohort | 642,073 resolved loans from mature vintages, 2012 to 2015 |
| Models compared | Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM, CatBoost |
| Selected on validation data | **CatBoost** with sigmoid calibration |
| Test set | 30,818 loans from January and February 2014 |
| Test ROC-AUC | **0.677** (95% interval 0.669 to 0.684) |
| Test PR-AUC | 0.277, against 0.162 for random ranking |
| Calibration on test | predicted 16.0%, observed 16.2% |
| Later loans, Mar 2014 to Dec 2015 | ROC-AUC 0.661, predicted 12.5%, observed 14.6%: risk is underestimated |

## The business problem

Most loan projects stop at "default or not". A lender needs more, and this project connects the steps:

```
Lending Club file -> DuckDB + SQL -> cleaning, leakage checks -> features -> time-ordered split
  -> 6 tuned models -> calibration -> selection -> saved model
  -> PD -> expected loss and profit -> policy status -> SHAP, what-if -> optimization, stress tests -> reports
```

The Streamlit app and the FastAPI service call the same code in `src/`, so they always give the same answer. Details are in [ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Run it

Python 3.12 or newer. Built and tested on 3.13.

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The trained model is included, so no download or training is needed.

```bash
pip install -r requirements-api.txt && uvicorn api.main:app     # API, docs at http://localhost:8000/docs
pip install -r requirements-dev.txt && python -m pytest         # tests
docker compose up --build                                       # API on 8000, app on 8501
```

## What the app does

One page, no sidebar, no login. Two modes at the top.

- **Individual customer.** Default probability, risk category, expected loss and profit, installment, policy recommendation, SHAP drivers, what-if analysis, interest rate scenarios, and PDF, Excel and CSV reports.
- **Multiple customers (CSV).** Automatic column mapping, validation with a list of bad rows, customer results, portfolio breakdowns, policy simulator, optimization, stress tests, comparison with traditional rules, drift detection and management reports.
- **Technical sections.** Data, SQL, model comparison, calibration, SHAP, fairness, experiment history, and evaluation against real outcomes.

| Batch results | Portfolio optimization |
|---|---|
| ![Batch results](assets/screenshots/04_batch_results.png) | ![Optimization](assets/screenshots/07_portfolio_optimization.png) |
| **What-if analysis** | **Model comparison** |
| ![What-if](assets/screenshots/05_what_if_analysis.png) | ![Models](assets/screenshots/08_model_comparison.png) |

More: [first screen](assets/screenshots/01_initial_interface.png), [CSV upload](assets/screenshots/03_batch_csv_upload.png), [portfolio intelligence](assets/screenshots/06_portfolio_intelligence.png), [mobile](assets/screenshots/10_mobile_result.png).

## Data

**Source:** [All Lending Club Loan Data](https://www.kaggle.com/datasets/wordsforthewise/lending-club), file `accepted_2007_to_2018Q4.csv.gz`.

**How this build got it:** Kaggle was not reachable from the build environment. The loans were rebuilt from public Git repositories that hold extracts of the same file, pinned to exact commits. 1,079,791 of 1,079,913 resolved 2012 to 2016 loans matched one to one, and the outcome and the five features checked agreed on all 589,419 loans shared with an independent copy. No synthetic data was used for training. See [DATASET_GUIDE.md](docs/DATASET_GUIDE.md).

| Window | Issued | Loans | Charge-off rate | 60-month share |
|---|---|---|---|---|
| Training | 2012-01 to 2013-06 | 106,728 | 15.96% | 20.7% |
| Validation | 2013-07 to 2013-09 | 37,565 | 15.56% | 27.3% |
| Calibration | 2013-10 to 2013-12 | 43,858 | 15.46% | 27.1% |
| Test | 2014-01 to 2014-02 | 30,818 | 16.23% | 27.2% |
| Later window, 36-month only | 2014-03 to 2015-12 | 423,104 | 14.56% | 0.0% |

Loans are split by issue date, never at random. Vintages too young to have finished are excluded, because their resolved loans are mostly early payoffs and early defaults.

**SQL and EDA.** Fifteen DuckDB queries in [`sql/`](sql) use CTEs, window functions, joins, `HAVING` and ranking. Their results are saved and shown in the app.

## Features and leakage

17 inputs become 20 features. Three are engineered: loan-to-income, monthly principal over monthly income, and revolving balance over income. Anything known only after the loan starts is blocked by a list that the tests enforce.

Lending Club's grade and interest rate are also excluded, because they already contain the lender's own risk decision. Adding the interest rate would lift test ROC-AUC from 0.677 to 0.687.

## Model comparison on the retrospective test set

| Model | ROC-AUC | PR-AUC | KS | Brier | Log loss | Calib. error | Recall | Precision | F1 | Accuracy |
|---|---|---|---|---|---|---|---|---|---|---|
| LightGBM | 0.6773 | 0.2786 | 0.2669 | 0.1286 | 0.4165 | 0.0060 | 0.6783 | 0.2407 | 0.3553 | 0.6006 |
| **CatBoost** | 0.6767 | 0.2773 | 0.2592 | 0.1286 | 0.4167 | 0.0052 | 0.6385 | 0.2443 | 0.3534 | 0.6208 |
| XGBoost | 0.6762 | 0.2775 | 0.2620 | 0.1287 | 0.4169 | 0.0060 | 0.6377 | 0.2447 | 0.3537 | 0.6218 |
| Logistic Regression | 0.6733 | 0.2721 | 0.2555 | 0.1290 | 0.4181 | 0.0051 | 0.6549 | 0.2396 | 0.3508 | 0.6067 |
| Random Forest | 0.6613 | 0.2655 | 0.2384 | 0.1300 | 0.4218 | 0.0097 | 0.6335 | 0.2361 | 0.3440 | 0.6079 |
| Decision Tree | 0.6469 | 0.2488 | 0.2126 | 0.1308 | 0.4249 | 0.0063 | 0.6433 | 0.2244 | 0.3327 | 0.5813 |

Recall, precision, F1 and accuracy use each model's KS-optimal cut-off from validation data.

**Why CatBoost?** It had the highest weighted score on validation data, which combines ranking, defaults found in the riskiest 20%, calibration, simulated profit, stability, speed and explainability:

| Model | Weighted score |
|---|---|
| CatBoost | 0.905 |
| Logistic Regression | 0.890 |
| XGBoost | 0.886 |
| LightGBM | 0.862 |
| Random Forest | 0.469 |
| Decision Tree | 0.184 |

The margin is small. The three boosted models and Logistic Regression are nearly tied, and on the test set LightGBM ranks slightly better. That is normal, and the choice was not changed after seeing the test set. It also says that the available data, not the algorithm, limits accuracy.

![Calibration](artifacts/plots/calibration_curve.png)

**Calibration.** Expected loss multiplies the probability by dollars, so a 10% prediction must mean about 10 defaults in 100. Sigmoid calibration cut the test calibration error from 0.93% to 0.52%.

![SHAP](artifacts/plots/shap_summary.png)

## Financial engine and policy

```
Expected credit loss = PD x LGD x EAD
Expected profit      = expected interest - expected credit loss - funding cost - operating cost
```

Loss given default is measured on real repayments: 51.6% of principal for 36-month loans and 62.4% for 60-month loans. So is the effect of early repayment on interest. Funding and operating costs are assumptions you can change. See [FINANCIAL_METHODOLOGY.md](docs/FINANCIAL_METHODOLOGY.md).

Three preset policies (Conservative, Balanced, Aggressive) take their default limits from validation data. Every applicant gets one of five statuses, including manual review and outside the supported domain.

## Optimization

A 0-1 linear program picks whole loans to maximize expected profit within a budget, a loss budget, a portfolio risk limit, a concentration limit and a per-customer cap. Tests compare it with brute force. See [OPTIMIZATION_FORMULATION.md](docs/OPTIMIZATION_FORMULATION.md).

**On 30,818 real test loans with the same $138.3M budget:**

| Approach | Pass rate | Defaults screened out | Observed charge-off rate, funded loans | Expected loss | Expected profit | Simulated profit, real outcomes |
|---|---|---|---|---|---|---|
| Traditional rules | 32.7% | 78.4% | 10.58% | $8.63M | $10.23M | $10.16M |
| ML policy | 45.9% | 71.9% | 9.85% | $6.85M | $9.00M | $8.57M |
| Optimized lending | 45.9% | 71.9% | 11.73% | $7.52M | $11.94M | $10.81M |

Charge-off rates are observed. Dollars are simulated. The ML policy funded the safest loans. The optimizer took more risk for higher rates and had the highest simulated profit. Traditional rules earned more simulated profit than the plain ML policy, because that policy turns away riskier loans that carried higher rates.

## Stress tests, monitoring and fairness

- **Stress tests** apply set changes to PD, LGD and funding cost. They are hypothetical, not forecasts.
- **Drift** compares each batch with the training data using the Population Stability Index.
- **Outcomes** can be uploaded later to measure real performance. The app recommends a review but never replaces the model itself.
- **Fairness.** The data has no protected characteristics, so fairness across them cannot be tested. Applicants earning under $40k are approved at 56% of the rate of the highest income group. See [MODEL_CARD.md](docs/MODEL_CARD.md).

## Power BI and API

- [`powerbi/`](powerbi) has CSV tables, DAX measures and build steps. There is no `.pbix` file, because Power BI Desktop is needed to make one.
- Endpoints: `GET /health`, `/model-info`, `/schema` and `POST /predict`, `/predict-batch`, `/what-if`, `/portfolio`, `/optimize`, `/stress-test`.

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"customer": {"annual_inc": 75000, "loan_amnt": 20000, "term": 36, "fico_score": 700, "dti": 18}}'
```

## Retrain

Run in a separate candidate directory. The scripts write new artifacts in place. Verify the original compressed file against the recorded SHA-256 before training. Keep the deployed folder intact until the candidate passes evaluation, integration tests and deployment-only startup. Standard mode caps the development window at 500,000 and keeps the later evaluation window separate.

```bash
pip install -r requirements-train.txt
python scripts/download_data.py
python scripts/prepare_data.py --source kaggle --mode standard   # quick: 50,000 loans, standard: 500,000, full: all
python scripts/train_models.py                   # about 3 minutes on 2 CPU cores
python scripts/build_artifacts.py
python scripts/evaluate_models.py
```

If another model wins, add its package to `requirements.txt`. A Colab version is in `notebooks/Complete_Colab_Training.ipynb`.

## Limitations

- Historical US loans from one lender, issued in 2012 and 2013 for training. Not validated for India or elsewhere, and converting currency does not fix that. All amounts are in USD.
- Only approved loans have outcomes. Rejected applicants are unknown, so results do not show how a policy would work on all applicants.
- The training split is by issue date, but outcomes were read from the 2019 file. A lender in mid-2013 would not yet have known them all.
- What-if results are model responses, not causal effects. Financial assumptions are simplified and stress scenarios are hypothetical.
- Past performance does not guarantee future performance. Real lending needs validation, governance and human oversight.

## Documentation

[Data dictionary](docs/DATA_DICTIONARY.md) · [Dataset guide](docs/DATASET_GUIDE.md) · [Model card](docs/MODEL_CARD.md) · [Architecture](docs/ARCHITECTURE.md) · [Finance](docs/FINANCIAL_METHODOLOGY.md) · [Optimization](docs/OPTIMIZATION_FORMULATION.md) · [UI guide](docs/UI_DESIGN_GUIDE.md) · [Testing](docs/TESTING_REPORT.md) · [Deployment](docs/DEPLOYMENT_GUIDE.md) · [Codex handoff](docs/CODEX_HANDOFF.md) · [Interview preparation](docs/INTERVIEW_PREPARATION.md) · [Status](docs/IMPLEMENTATION_STATUS.md)
