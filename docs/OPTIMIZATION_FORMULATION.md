# Optimization formulation

**Problem.** There are more good applications than money. Which whole loans should be funded?

For loan i: L_i is the amount, p_i the default probability, e_i the expected loss and π_i the expected profit. The decision x_i is 1 if the loan is funded and 0 if not.

**Maximize** Σ π_i x_i

**Subject to**

| Limit | Constraint |
|---|---|
| Budget | Σ L_i x_i ≤ B |
| Loss budget | Σ e_i x_i ≤ E |
| Portfolio risk | Σ L_i (p_i − p_max) x_i ≤ 0 |
| Concentration, for each purpose k | Σ_{i in k} L_i x_i ≤ s·B |
| Per customer | x_i = 0 if L_i > cap |
| Policy | x_i = 0 if not eligible, or in review and not cleared |
| Whole loans | x_i ∈ {0, 1} |

## Making the risk limit linear

The limit is on a ratio: Σ L_i p_i x_i / Σ L_i x_i ≤ p_max. The denominator is positive, so multiply through and move everything to the left. That gives the linear row above. An empty portfolio also satisfies it.

The concentration limit is a share of the *budget*, not of the money actually lent.

## Solving

This is a 0-1 knapsack problem with extra rows, which is NP-hard. HiGHS solves it by branch and bound through `scipy.optimize.milp`. It solves the problem with fractional loans for an upper bound, then searches whole-loan solutions until the gap between the two is small.

The app reports what the solver actually proved:

- **Optimal (proven within a gap)**: no portfolio can be better by more than the gap shown, 0.05% by default.
- **Best solution found in the time limit, not proven optimal.**
- **No eligible candidates** or **Infeasible.** With these limits, funding nothing is always allowed, so "infeasible" should not occur in normal use.

## Fair comparison

First come first served, lowest risk first, highest profit first and traditional rules run under the same limits. Each takes loans in order and skips any that would break a limit. The first three choose from the same eligible list as the optimizer. Traditional rules use their own screen: FICO 690 or more, debt-to-income up to 25%, loan-to-income up to 35%.

## Checks

Five random 12-loan problems are compared with all 4,096 combinations. Other tests check every limit on a 1,000-customer batch and confirm that a timed-out solution is never called optimal.

## What it does not do

It treats the PDs as exact and defaults as independent, and it decides for one batch at one moment.
