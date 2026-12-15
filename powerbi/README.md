# Power BI

`data/` holds nine tables from the 1,000-customer **synthetic demo batch**. For your own batch, run an analysis in the app and choose **Management Reports > Power BI tables (ZIP)**. The optimization table appears only after you run an optimization.

There is no `.pbix` file. Power BI Desktop is needed to create and check one, and it was not available. The measures below were written from the table structure but have not been run in Power BI.

## Tables

| Table | One row per |
|---|---|
| `fact_customer_assessment` | Customer |
| `dim_risk_category` | Risk category, with sort order and color |
| `dim_policy_status` | Policy status, with sort order |
| `portfolio_summary` | Metric |
| `segment_analysis` | Segment within a segment type |
| `model_performance` | Model and evaluation window |
| `policy_comparison` | Policy |
| `optimization_results` | Selection strategy |
| `stress_testing_results` | Scenario |

## Relationships

```
dim_risk_category[risk_category]  1 ---> *  fact_customer_assessment[risk_category]
dim_policy_status[policy_status]  1 ---> *  fact_customer_assessment[policy_status]
```

Both filter in one direction, from the dimension to the fact table. The other tables are already summarized, so leave them unconnected.

## Build the dashboard

1. **Get data > Text/CSV** and load each file in `data/`. Check that probabilities are Decimal Number.
2. In **Model view**, create the two relationships above.
3. Sort `risk_category` by `sort_order`: select the column, then **Column tools > Sort by column**. Do the same for `policy_status`.
4. Add the measures in `measures.dax` one at a time with **New measure**. Format the probabilities and rates as percentages.
5. Build four pages:

| Page | Visuals |
|---|---|
| Overview | Cards: Total Loan Amount, Exposure Weighted PD, Expected Credit Loss, Expected Profit, Eligibility Rate. Column chart: Customers by risk_category. Bar chart: Customers by policy_status |
| Segments | Bar chart: `segment_analysis[average_pd]` by `segment`, with a `segment_type` slicer set to single select. Table with exposure, loss and profit |
| Decisions | Column charts: expected_profit by policy and by strategy. Card: Capital Utilization |
| Risk | Column chart: loss and profit by scenario. Table: `model_performance` filtered to dataset = test |

6. Use #0969DA as the main color and the colors in `dim_risk_category` for risk.
