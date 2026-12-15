# Financial methodology

Everything is in USD and covers the full contract, because the model's outcome does too. Amounts are not discounted.

## Symbols

| | Meaning | Source |
|---|---|---|
| PD | Probability of charge-off | Model |
| P, n, r | Principal, months, annual rate | Application |
| LGD | Share of principal lost after recoveries | Measured: 51.6% (36 months), 62.4% (60 months) |
| EAD | Exposure at default | 100% of principal by default |
| c | Annual funding rate | Assumption, 3% |
| o | Operating cost, share of principal | Assumption, 1% |
| φ_R, φ_D | Share of contract interest received from repaid and charged-off loans | Measured: 0.809, 0.626 (36 months) and 0.701, 0.527 (60 months) |

The measured values are dollar-weighted over 57,833 mature loans with repayment records. They use data from after the training period, so they are realistic assumptions, not something a lender would have known in 2013.

## Installment

With monthly rate i = r / 12:

**A = P · i / (1 − (1 + i)^−n)**

## Expected credit loss

**ECL = PD × LGD × EAD**

LGD is measured against *original* principal, so it already reflects principal repaid before default. That is why EAD can be the full loan. This is a simplified estimate, not IFRS 9 or CECL.

## Expected profit

Let BY be the contract's balance-years: the sum of monthly opening balances divided by 12. Contract interest is exactly r × BY. Borrowers repay early or default, so only part of BY happens:

**E[BY] = BY × ((1 − PD) φ_R + PD φ_D)**

| Term | Formula |
|---|---|
| Expected interest | r × E[BY] |
| Funding cost | c × E[BY]. Money is funded only while it is lent |
| Operating cost | o × P |
| **Expected profit** | r·E[BY] − PD·LGD·EAD − c·E[BY] − o·P |

Principal repayments never count as income. Interest paid before default is counted once, inside E[BY]. Lost principal is counted once, inside ECL.

### Break-even probability

Profit is a straight line in PD. Setting it to zero gives

**PD\* = ((r − c)·BY·φ_R − o·P) / ((r − c)·BY·(φ_R − φ_D) + LGD·EAD)**

A loan with a PD above this loses money on average.

### Worked example

$10,000 for 36 months at 13%, with a PD of 12%:

| | |
|---|---|
| Installment | $336.94 |
| Contract interest | $2,129.82 |
| Expected interest, 78.7% of the contract | $1,676.26 |
| Expected credit loss, 12% × 51.6% × $10,000 | −$619.20 |
| Funding cost | −$386.83 |
| Operating cost | −$100.00 |
| **Expected profit** | **$570.23** |
| Break-even PD | 22.4% |

`notebooks/06_Financial_Analytics.ipynb` runs the same engine step by step.

## Interest rate scenarios

The rate changes dollars, not PD, because the model does not use the rate. Real borrowers may react: a higher rate raises the payment and can drive safer customers away.

## Stress tests

| Scenario | PD | LGD | Funding |
|---|---|---|---|
| Normal | x1.0 | +0 | +0 |
| Mild downturn | x1.3 | +5 points | +0.5 points |
| Severe downturn | x1.8 | +12 points | +1.5 points |

PD is capped at 100% and LGD at 0% to 100%. Contract rates stay fixed, because the loans are already priced. These are chosen settings, not forecasts.

## Not included

Taxes, capital charges, origination fees, late fees, collection staff, timing of cash flows and links between defaults.
