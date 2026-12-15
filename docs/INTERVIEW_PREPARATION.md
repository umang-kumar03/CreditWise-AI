# Interview preparation

Short answers in plain English, with the numbers from this project. Learn the idea, then say it in your own words. Read the code behind any answer you plan to use, and be ready to say which parts you wrote, changed or had AI help with.

## One-minute summary

"CreditWise AI predicts the chance that a personal loan is charged off, then turns that chance into lending decisions. I used real Lending Club data: 642,073 finished loans. I split them by date, compared six models and calibrated the probabilities. CatBoost was selected with a test ROC-AUC of 0.677. A financial engine converts the probability into expected loss and profit, and an integer program chooses loans for a limited budget. I also tested it on later loans and found it underestimates risk there, so the app includes monitoring."

## Data

**Why Lending Club?** It is real, large and public, and it records how each loan ended. It also has loan dates, so I can test on later loans as a bank would.

**Why only one training dataset?** Datasets such as German Credit define default differently and have different columns and countries. Mixing them would blur what the target means.

**Is it the Kaggle file?** It is the same loans, rebuilt from public extracts because Kaggle was not reachable. 1,079,791 loans matched one to one, and the fields I checked agreed completely with an independent copy of 589,419 loans.

**What is data leakage?** Using information you would not have when you make the prediction. `recoveries` only exists after a default, so a model using it looks perfect and is useless. I block those columns with a list, and a test fails if one is used.

**Why leave out grade and interest rate?** Lending Club set them after judging the borrower, so they contain its risk decision. Adding the rate raises AUC only from 0.677 to 0.687, and a lender would not have it before pricing.

**Why chronological splitting?** A bank trains on the past and predicts the future. A random split lets the model learn from loans issued after the ones it is tested on.

**Why drop recent loans?** A 5-year loan from 2016 cannot have finished by 2019 unless it ended early. Those that did are early payoffs and early defaults, so their default rate is misleading.

## Models

**Why six algorithms?** They go from simple to complex. Logistic Regression is the baseline, one tree is easy to read, Random Forest averages trees to cut variance, and the three boosting libraries add trees that fix earlier errors. If a simple model is nearly as good, you should know.

**Which won?** CatBoost, but narrowly. Test ROC-AUC was 0.677 for LightGBM, 0.677 for CatBoost and 0.673 for Logistic Regression. I chose on validation data and did not switch after seeing the test set, because that would make the test result too optimistic.

**Isn't 0.68 low?** It is moderate. It means that for a random defaulter and a random repayer, the model gives the defaulter the higher risk about 68% of the time. Job loss or illness after the loan starts is not in the application. A much higher score on this data would make me look for leakage.

**Why not accuracy?** About 84% of test loans were repaid. A model that says "everyone repays" is 84% accurate and finds no defaults. I use ROC-AUC, PR-AUC, KS and calibration.

**What is KS?** The largest gap between the score distributions of good and bad borrowers. Here it is 0.26. **Gini** is 2 × AUC − 1.

**How did you handle class imbalance?** I tested class weights. They did not improve ranking and pushed the average prediction from about 17% to 48%. Expected loss needs true probabilities, so I kept the natural balance and moved the decision cut-off.

**What are monotone constraints?** Rules such as "a higher credit score never raises risk". They stop the trees from learning noise and make what-if results sensible.

## Probability and calibration

**What is default probability (PD)?** The chance that the loan is charged off before its contract ends. It is not a 12-month regulatory PD.

**What is calibration?** Among loans predicted at 10%, about 10% should default. I used Platt scaling, a logistic regression on the model's log-odds: logit(PD) = 1.076 × logit(p) + 0.021. The test calibration error fell from 0.93% to 0.52%.

**Does calibration change AUC?** Not with Platt scaling and a positive slope, because the order of the loans stays the same.

**Why not isotonic?** It was no better here, it creates ties, and it breaks the exact link between SHAP values and the final probability.

## Finance

**What are PD, LGD and EAD?** The chance of default, the share lost if it happens, and the amount owed at that time.

**What is expected credit loss?** PD × LGD × EAD. For a $10,000 loan with a 12% PD and 51.6% LGD it is $619.

**Where does the LGD come from?** From real repayments: 51.6% for 36-month loans and 62.4% for 60-month loans, after recoveries.

**How is profit calculated?** Expected interest, minus expected loss, funding cost and operating cost. Principal coming back is not profit. I also adjust for early repayment: borrowers who repaid a 36-month loan paid only about 81% of the contract interest.

**What is a break-even PD?** Profit falls in a straight line as PD rises. The break-even PD is where it reaches zero.

## Optimization

**Why is it useful?** Picking the best loans one at a time ignores shared limits. The optimizer chooses the whole set at once.

**What kind of problem is it?** A 0-1 knapsack with extra constraints. It is NP-hard, and HiGHS solves it by branch and bound.

**How did you handle the portfolio risk limit?** It is a ratio: Σ L·p·x / Σ L·x ≤ p_max. Multiplying by the positive denominator gives Σ L (p − p_max) x ≤ 0, which is linear.

**How do you know the answer is right?** Small problems match a check of all 4,096 combinations. For large ones I report the solver's gap and only say "optimal" when it is proven.

**Does optimization beat simple rules?** On 30,818 real test loans it had the highest simulated profit, $10.8M against $10.2M for traditional rules. It also had the highest observed charge-off rate, 11.7%, because it accepts risk when the rate pays for it. The plain ML policy had the lowest, 9.8%. These are simulations on loans that were already approved.

## Explanation, scenarios and monitoring

**How does SHAP work?** It shares the prediction among the features as Shapley values share a payoff among players: each feature's average contribution over all orders of adding features. The contributions add up to the model's output in log-odds.

**Why log-odds?** The model adds up in log-odds, not in probability. The app converts the total at the end.

**How does What-If work?** It changes the inputs, rebuilds the ratios and runs the same saved model. It shows how the model responds. It does not prove that a smaller loan would change this person's behavior.

**How does batch prediction work?** Upload, map columns, validate, then score all valid rows with the same function the form uses. Bad rows are listed separately. Nothing is retrained.

**What is data drift?** New applicants look different from the training data. PSI = Σ (actual − expected) × ln(actual / expected) over bins. Under 0.10 is usually called stable and over 0.25 a large shift. These are rules of thumb.

**Is drift the same as a worse model?** No. Only real outcomes show that. On loans from 2014 and 2015 the model predicted 12.5% and 14.6% defaulted. I would recalibrate first, then retrain if ranking also fell.

## Judgment

**Is the model fair?** I cannot say. The data has no protected characteristics to test. I did find that applicants earning under $40k are approved at 56% of the rate of the top income group. A real lender would need legal and fairness review.

**What are the main limitations?** Old US data, only approved loans, self-reported income, moderate accuracy and simplified finance. It is not valid for Indian borrowers.

**What is reject inference?** Estimating how rejected applicants would have behaved. I did not do it because their outcomes do not exist in the data.

**How is this different from a basic loan prediction project?** Time-based testing, calibrated probabilities, dollars instead of labels, policy rules with manual review, optimization under constraints, and monitoring with real outcomes.

**What would you do next?** Run it on the original Kaggle file, test recalibration over time, use survival analysis for *when* a loan defaults, and try economic variables.

## Questions to ask yourself before the interview

- Can I derive the installment formula and the break-even PD on paper?
- Can I explain one SHAP chart from the app?
- Can I explain why LightGBM is slightly better on test but was not chosen?
- Can I open `src/finance/engine.py` and `src/optimization/portfolio.py` and explain each part?
