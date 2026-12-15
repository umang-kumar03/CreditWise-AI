# Data dictionary

## Model inputs (17)

All are known when the customer applies. Required means the value is never filled in: without it the app asks for more information.

| Name | Label | Unit | Required | Lending Club column | Meaning |
|---|---|---|---|---|---|
| `annual_inc` | Annual Income ($) | USD / year | Yes | `annual_inc` | Self-reported gross annual income at application. |
| `loan_amnt` | Loan Amount ($) | USD | Yes | `loan_amnt` | Requested principal. |
| `term` | Loan Term (Months) | months | Yes | `term` | Contract length. The model supports 36 and 60 months. |
| `fico_score` | Credit Score (FICO) | points | Yes | `fico_range_low + 2` | FICO score at application. Training used the midpoint of the 5-point reported band. |
| `dti` | Debt-to-Income Ratio (%) | % | Yes | `dti` | Monthly debt payments, excluding mortgage and this loan, over monthly income. |
| `delinq_2yrs` | Number of Delinquencies | count, last 2 years | No | `delinq_2yrs` | 30+ day past-due incidents in the last two years. |
| `emp_length` | Employment Length (Years) | years, 10 = 10 or more | No | `emp_length` | Years in current employment, capped at 10. 0 means under one year. |
| `credit_history_months` | Credit History (Months) | months | No | `issue_d - earliest_cr_line` | Months between the earliest credit line and the application. |
| `home_ownership` | Home Ownership | category | No | `home_ownership` | Housing status reported by the applicant. |
| `purpose` | Loan Purpose | category | No | `purpose` | Stated reason for borrowing. |
| `revol_bal` | Revolving Balance ($) | USD | No | `revol_bal` | Total revolving credit balance. |
| `revol_util` | Credit Utilization (%) | % | No | `revol_util` | Revolving balance over revolving limit. |
| `open_acc` | Open Credit Accounts | count | No | `open_acc` | Open credit lines. |
| `total_acc` | Total Credit Accounts | count | No | `total_acc` | Credit lines ever opened. |
| `inq_last_6mths` | Credit Inquiries (6 Months) | count | No | `inq_last_6mths` | Hard inquiries in the last six months. |
| `mort_acc` | Mortgage Accounts | count | No | `mort_acc` | Mortgage accounts. |
| `pub_rec` | Derogatory Public Records | count | No | `pub_rec` | Derogatory public records. |

## Engineered features

| Name | Formula |
|---|---|
| `loan_to_income` | loan_amnt / annual_inc |
| `principal_to_income` | (loan_amnt / term) / (annual_inc / 12). Uses no interest rate, so it is known before pricing |
| `revol_bal_to_income` | revol_bal / annual_inc |

## Not model inputs

| Name | Use |
|---|---|
| `customer_id` | Identification only |
| `int_rate` | Proposed annual rate in percent. Used for installment and profit only |

## Values and cleaning rules

- **Purpose:** debt_consolidation, credit_card, home_improvement, other, major_purchase, small_business, car, medical, moving, vacation, house, wedding, renewable_energy. Old `educational` loans are grouped with `other`.
- **Home ownership:** MORTGAGE, RENT, OWN, OTHER. `ANY` and `NONE` become OTHER.
- **Employment length:** "10+ years" is 10 and "< 1 year" is 0. "n/a" is missing and gets its own flag, because those borrowers default more often.
- **Credit score:** mapped to the middle of its 5-point band (675 to 679 becomes 677), in training and in the app.
- **Missing optional values:** training median or most common category.
- **Outliers:** capped at the 0.1 and 99.9 percentiles of the training data.

## Model outputs

| Name | Meaning |
|---|---|
| `predicted_pd` | Calibrated probability of charge-off over the whole contract |
| `repayment_probability` | 1 - predicted_pd. Not an approval probability and not model confidence |
| `risk_category` | Low under 10%, Medium 10% to 20%, High 20% and over |
| `expected_credit_loss`, `expected_profit`, `installment`, `breakeven_pd` | See FINANCIAL_METHODOLOGY.md |
| `policy_status`, `policy_reason` | Recommendation and the rule behind it |

## Columns that can never be features

**Known only after the loan starts:** `charged_off`, `collection_recovery_fee`, `debt_settlement_flag`, `debt_settlement_flag_date`, `default`, `deferral_term`, `hardship_amount`, `hardship_dpd`, `hardship_end_date`, `hardship_flag`, `hardship_last_payment_amount`, `hardship_length`, `hardship_loan_status`, `hardship_payoff_balance_amount`, `hardship_reason`, `hardship_start_date`, `hardship_status`, `hardship_type`, `last_credit_pull_d`, `last_fico_range_high`, `last_fico_range_low`, `last_pymnt_amnt`, `last_pymnt_d`, `loan_status`, `next_pymnt_d`, `orig_projected_additional_accrued_interest`, `out_prncp`, `out_prncp_inv`, `payment_plan_start_date`, `pymnt_plan`, `recoveries`, `settlement_amount`, `settlement_date`, `settlement_percentage`, `settlement_status`, `settlement_term`, `target`, `total_pymnt`, `total_pymnt_inv`, `total_rec_int`, `total_rec_late_fee`, `total_rec_prncp`

**The lender's own decision:** `funded_amnt`, `funded_amnt_inv`, `grade`, `initial_list_status`, `installment`, `int_rate`, `sub_grade`, `verification_status`
