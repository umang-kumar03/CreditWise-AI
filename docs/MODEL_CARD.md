# Model card

> Archived baseline from the supplied project. See [current verification and limitations](VERIFICATION.md) for independent checks, data access and release status.

| | |
|---|---|
| Model | CatBoost, sigmoid calibration |
| Version | `catboost-20261215.1357` |
| Predicts | Probability that a US personal loan is charged off at any time before its contract ends |
| Does not predict | A 12-month PD, a regulatory lifetime PD, or whether a bank will approve the loan |
| Inputs | 17 application fields, 20 features |
| Settings | `{"learning_rate": 0.05, "l2_leaf_reg": 10, "iterations": 300, "depth": 5}`, seed 42 |
| Supported | 36 or 60 months, $1,000 to $35,000, FICO 660 to 850, debt-to-income up to 35% |
| Intended use | Education and portfolio demonstration, with a person making the decision |
| Not for | Real lending decisions, other countries, existing accounts, business loans |

## Data

| Window | Issued | Loans | Charge-off rate | 60-month share |
|---|---|---|---|---|
| Training | 2012-01 to 2013-06 | 106,728 | 15.96% | 20.7% |
| Validation | 2013-07 to 2013-09 | 37,565 | 15.56% | 27.3% |
| Calibration | 2013-10 to 2013-12 | 43,858 | 15.46% | 27.1% |
| Test | 2014-01 to 2014-02 | 30,818 | 16.23% | 27.2% |
| Later window, 36-month only | 2014-03 to 2015-12 | 423,104 | 14.56% | 0.0% |

## Training

- Each model is tuned by random search on three expanding, time-ordered folds of 40,000 training loans. Preprocessing is refitted inside every fold.
- Tree models have monotone limits. For example, a higher credit score can never raise the predicted risk.
- Class weights were tested and rejected. For CatBoost they moved the average prediction from 16.8% to 47.7%, against a real rate of 16.2%, without better ranking.

## Validation results (used to choose the model)

| Model | ROC-AUC | PR-AUC | KS | Brier | Log loss | Calib. error | Recall | Precision | F1 | Accuracy |
|---|---|---|---|---|---|---|---|---|---|---|
| XGBoost | 0.6799 | 0.2691 | 0.2624 | 0.1244 | 0.4053 | 0.0074 | 0.6179 | 0.2426 | 0.3484 | 0.6404 |
| LightGBM | 0.6799 | 0.2699 | 0.2589 | 0.1243 | 0.4052 | 0.0053 | 0.6516 | 0.2342 | 0.3446 | 0.6142 |
| **CatBoost** | 0.6797 | 0.2704 | 0.2613 | 0.1243 | 0.4053 | 0.0048 | 0.6165 | 0.2424 | 0.3479 | 0.6404 |
| Logistic Regression | 0.6770 | 0.2685 | 0.2576 | 0.1245 | 0.4061 | 0.0054 | 0.6362 | 0.2365 | 0.3448 | 0.6237 |
| Random Forest | 0.6600 | 0.2557 | 0.2304 | 0.1259 | 0.4111 | 0.0064 | 0.6165 | 0.2274 | 0.3322 | 0.6143 |
| Decision Tree | 0.6479 | 0.2394 | 0.2178 | 0.1264 | 0.4137 | 0.0051 | 0.6591 | 0.2159 | 0.3252 | 0.5744 |

| Model | Weighted score |
|---|---|
| CatBoost | 0.905 |
| Logistic Regression | 0.890 |
| XGBoost | 0.886 |
| LightGBM | 0.862 |
| Random Forest | 0.469 |
| Decision Tree | 0.184 |

The weights are in `configs/config.yaml`. Speed was measured on one machine, so its score can change between runs. With margins this small, a rerun could select another of the top four models.

## Test results (opened once, after the choice)

| Model | ROC-AUC | PR-AUC | KS | Brier | Log loss | Calib. error | Recall | Precision | F1 | Accuracy |
|---|---|---|---|---|---|---|---|---|---|---|
| LightGBM | 0.6773 | 0.2786 | 0.2669 | 0.1286 | 0.4165 | 0.0060 | 0.6783 | 0.2407 | 0.3553 | 0.6006 |
| **CatBoost** | 0.6767 | 0.2773 | 0.2592 | 0.1286 | 0.4167 | 0.0052 | 0.6385 | 0.2443 | 0.3534 | 0.6208 |
| XGBoost | 0.6762 | 0.2775 | 0.2620 | 0.1287 | 0.4169 | 0.0060 | 0.6377 | 0.2447 | 0.3537 | 0.6218 |
| Logistic Regression | 0.6733 | 0.2721 | 0.2555 | 0.1290 | 0.4181 | 0.0051 | 0.6549 | 0.2396 | 0.3508 | 0.6067 |
| Random Forest | 0.6613 | 0.2655 | 0.2384 | 0.1300 | 0.4218 | 0.0097 | 0.6335 | 0.2361 | 0.3440 | 0.6079 |
| Decision Tree | 0.6469 | 0.2488 | 0.2126 | 0.1308 | 0.4249 | 0.0063 | 0.6433 | 0.2244 | 0.3327 | 0.5813 |

95% bootstrap intervals for CatBoost: ROC-AUC 0.669 to 0.684, PR-AUC 0.266 to 0.288, KS 0.246 to 0.275, Brier 0.1262 to 0.1310.

At the 16.0% cut-off the model catches 64% of defaults, and 24% of the loans it flags do default.

## Later window: 36-month loans, March 2014 to December 2015

| Model | ROC-AUC | PR-AUC | KS | Brier | Log loss | Calib. error | Recall | Precision | F1 | Accuracy |
|---|---|---|---|---|---|---|---|---|---|---|
| LightGBM | 0.6613 | 0.2358 | 0.2337 | 0.1198 | 0.3959 | 0.0191 | 0.4825 | 0.2319 | 0.3133 | 0.6920 |
| **CatBoost** | 0.6607 | 0.2347 | 0.2317 | 0.1199 | 0.3963 | 0.0202 | 0.4253 | 0.2393 | 0.3063 | 0.7195 |
| XGBoost | 0.6600 | 0.2344 | 0.2310 | 0.1199 | 0.3963 | 0.0188 | 0.4334 | 0.2376 | 0.3069 | 0.7150 |
| Logistic Regression | 0.6572 | 0.2320 | 0.2277 | 0.1202 | 0.3972 | 0.0198 | 0.4560 | 0.2335 | 0.3088 | 0.7029 |
| Random Forest | 0.6339 | 0.2135 | 0.1951 | 0.1216 | 0.4029 | 0.0217 | 0.3824 | 0.2202 | 0.2795 | 0.7130 |
| Decision Tree | 0.6100 | 0.1896 | 0.1640 | 0.1227 | 0.4075 | 0.0242 | 0.3674 | 0.2036 | 0.2620 | 0.6988 |

The model predicts 12.5% and 14.6% default. It still ranks applicants but underestimates the level of risk. A live system would need recalibration by then.

## Calibration

Logit(PD) = 1.076 x logit(p) + 0.021, fitted on October to December 2013. Sigmoid, isotonic and no calibration were compared by fitting on October and November and judging on December. On the test set the calibration error fell from 0.0093 to 0.0052.

## Explanations

SHAP values come from CatBoost's built-in exact TreeSHAP and match the `shap` package in the tests. They are in calibrated log-odds and add up exactly to the displayed probability. They describe the model, not causes.

## Fairness

The data has no race, gender, age or similar field, so fairness across those groups **cannot be assessed**. Nothing here shows the model is unbiased.

Groups that can be measured, on the test set with the Balanced cut-off:

| Group | Segment | Loans | Observed | Predicted | Approved | Repayers declined |
|---|---|---|---|---|---|---|
| Employment category | 1-2 years | 4,323 | 16.4% | 15.5% | 68% | 28% |
| Employment category | 10+ years | 10,613 | 15.3% | 15.7% | 67% | 29% |
| Employment category | 3-5 years | 5,863 | 16.1% | 15.7% | 67% | 29% |
| Employment category | 6-9 years | 6,012 | 16.1% | 16.3% | 65% | 31% |
| Employment category | Not provided | 1,772 | 21.7% | 19.3% | 48% | 47% |
| Employment category | Under 1 year | 2,235 | 17.0% | 15.7% | 67% | 29% |
| Home ownership | Mortgage | 16,390 | 14.9% | 14.8% | 70% | 26% |
| Home ownership | Own | 2,970 | 16.5% | 16.9% | 62% | 35% |
| Home ownership | Rent | 11,458 | 18.1% | 17.5% | 60% | 35% |
| Income group | $120k and over | 3,690 | 11.8% | 11.4% | 83% | 15% |
| Income group | $40k-60k | 8,392 | 17.7% | 18.1% | 59% | 37% |
| Income group | $60k-80k | 7,359 | 16.8% | 16.3% | 66% | 29% |
| Income group | $80k-120k | 7,145 | 13.9% | 13.4% | 75% | 21% |
| Income group | Under $40k | 4,232 | 20.2% | 19.8% | 46% | 50% |
| Loan duration | 36 months | 22,437 | 12.7% | 12.5% | 82% | 16% |
| Loan duration | 60 months | 8,381 | 25.7% | 25.3% | 21% | 76% |

Predictions are close to observed rates in most groups. Approval rates still differ a lot by income, and income can stand in for protected characteristics.

## Known weaknesses

- Moderate ranking power. Application data alone cannot separate most good and bad loans.
- Only approved loans were seen.
- Income, employment and purpose are self-reported, and income was often not verified.
- Joint applications, which Lending Club introduced late in the later window, are scored on the first applicant's income.
