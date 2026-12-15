# Verification of the provisional release

The original [Kaggle dataset](https://www.kaggle.com/datasets/wordsforthewise/lending-club) was inaccessible through the cloud proxy (HTTP 403). The required file is `accepted_2007_to_2018Q4.csv.gz`. The digest in the dataset manifest is an expected value only. File size, checksum, full schema, missing counts, duplicates and record-level agreement with the extracts remain unverified. The supplied guide attributes the 33 extra rows (2,260,701 versus 2,260,668) to footers. That explanation still requires inspection of the original.

## Evidence and limits

- The 53 files listed by the supplied artifact manifest matched their byte counts and SHA-256 hashes. Model, preprocessor and sigmoid calibrator loaded under Python 3.13.5. Version `catboost-20261215.1357` remains unchanged.
- The six model comparisons, split sizes, SQL, analysis charts and historical strategies are supplied results. No model was fitted in this verification. The weighted validation score considers ranking, default capture, calibration, profit, stability, latency and explainability. LightGBM's higher reported test AUC does not justify selecting on the test set.
- Rescoring the private 1,000-row reconstructed sample matched 1,000 outcomes. ROC-AUC was 0.66994, PR-AUC 0.28753, Brier 0.13498, observed defaults 17.1% and mean predicted risk 15.84%. The sample's provenance and independence cannot be established without the original cohort. One complete row gave PD 0.3135570771 through Streamlit individual and batch assessment and FastAPI.
- The shipped model uses a fixed application feature allowlist. Repayment, hardship and settlement fields are excluded. The pipeline fits preprocessing on training loans and uses only Fully Paid (0) and Charged Off (1) in mature origination windows. The snapshot lacks reliable historical label availability. These are retrospective comparisons, even with chronological partitions.
- The baseline latency score included test inference time, and the repayment estimates used for profit scoring included later vintages. Future training defers test scoring until selection and limits financial estimates to vintages through June 2013. This cannot retroactively correct the existing model. Calibration still uses later outcomes than the validation quarter.
- Future preparation checks the gzip digest, counts nulls by input column, rejects duplicate or missing loan IDs and records excluded rows. Private exports for 10, 100, 1,000 and 10,000 rows use test loans where available. The outcome date is the observation snapshot, not an individual default date. Only synthetic examples are offered publicly. Redistribution rights for historical records were not established.

## Local verification

The unmodified ZIP passed lint and 137 tests with two missing-data skips. The two full-data tests require cohort.parquet and scored_test.parquet. Public checkouts also lack the private CSV pair required by four historical checks. The CI workflow installs the pinned development dependencies, runs lint and pytest including checksum and API tests, and separately runs a deployment-only Streamlit prediction.

Chromium exercised the deployment-only app, including desktop and mobile, what-if, model comparison, optimization, and synthetic uploads at all four sizes. CSV row counts matched. Individual and portfolio PDFs, Excel files and the Power BI ZIP opened. Power BI Desktop was not run. The default form produced 10.45% PD, approximately $1,079 expected loss, $906 expected profit and a $659.52 installment. SHAP contributions are on the calibrated log-odds scale. The screenshots in assets/screenshots are local captures.

No live service, original-file evaluation, independent six-model reproduction or real-world lending validity is claimed.

## Regression checks and changes

- Validated the native upload remove button and checked isolation across two Chromium contexts. A missing-column message rendered dollar signs as math. The corrected message uses USD and was rechecked in Chromium.
- Added checks for invalid PD, LGD and exposure, ambiguous prediction IDs, model version mismatches, duplicate historical loans, late repayment vintages, and holdout export schema. Missing risk inputs remain unscored.
- Independently discounted 36 payments and accumulated opening balances month by month. At 11.5% on $20,000, the default form's payment was $659.52, expected loss $1,078.86 and expected profit $906.21. The test suite also compares small optimization problems with exhaustive search and simulates solver failures.
- The prepared dataset and model metadata agree on cohort fingerprint and all five split counts. This checks internal consistency only. No dependency pins changed. The public notebooks omit stored output to avoid republishing example rows.
