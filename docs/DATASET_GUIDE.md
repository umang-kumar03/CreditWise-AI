# Dataset guide

> Archived baseline from the supplied project. See [current verification and limitations](VERIFICATION.md) for independent checks, data access and release status.

## The dataset

| | |
|---|---|
| Name | All Lending Club Loan Data |
| Kaggle | https://www.kaggle.com/datasets/wordsforthewise/lending-club |
| File | `accepted_2007_to_2018Q4.csv.gz` |
| Rows | 2,260,701 lines, of which 2,260,668 are loans. The rest are footer lines |
| Columns | 151 in the original file |
| Last payment recorded | 2019-03 |

## How this build got the data

The build environment could not reach Kaggle. Four public Git repositories hold extracts of the same file, so the loans were rebuilt from them. Only the data files were read. None of their code was used.

| Extract | Repository at pinned commit | What it provides |
|---|---|---|
| full rows | [link](https://github.com/Pc021/credit-risk-survival-analysis/tree/fd6c983be76eb890f11dbe08c550da91f80b06bb) | Every row of the Kaggle file, 20 of its 151 columns, values unmodified |
| resolved features | [link](https://github.com/charanteja101/credit-scoring-system/tree/a297584bcc263989234b46a7b98136f6b0ad1849) | Resolved 2012-2016 loans with the bureau columns missing from full_rows |
| full columns sample | [link](https://github.com/Juan-Ferreyra/Lending-club-riesgo-crediticio/tree/28fbd2b8c980bd86c0a87010fe3fee50c4f36fce) | 115,000 resolved loans with all 151 original columns. Used for repayment cash flows and as a check |
| cross check | [link](https://github.com/Sanaurrehmanarain/dynamic-credit-risk-xai/tree/0f626054bc867e2e2c5d003da021eafab20be857) | Independent 36-month extract with loan ids. Used only to verify the join |

### Is it really the same data?

The second extract has no loan ID, so it was joined to the first on twelve exact attributes, including issue month, amount, income, credit score, debt ratio, utilization and outcome.

| Check | Result |
|---|---|
| Resolved 2012 to 2016 loans matched one to one | 1,079,791 of 1,079,913 |
| Agreement with the 151-column sample on 92,162 loans | 100% for outcome, purpose, delinquencies, revolving balance, total accounts and inquiries |
| Agreement with an independent 36-month extract on 589,419 loans | 100% on the same fields |

What this does not prove: the original Kaggle file itself was never opened or hashed in this build. Rerun with Kaggle access to close that gap. The 122 unmatched loans are left out.

Two of these repositories publish no license that we confirmed, so this project does not redistribute their files. It ships only statistics and 1,000 anonymous test loans. One of them describes the Kaggle dataset as CC0. Check the dataset page before you reuse it.

## Get the data

**Kaggle (preferred).** Create an API token on Kaggle and set `KAGGLE_USERNAME` and `KAGGLE_KEY`, then:

```bash
pip install -r requirements-train.txt
python scripts/download_data.py                  # tries kagglehub, then the Kaggle CLI
python scripts/prepare_data.py --source kaggle
```

**By hand.** Download the file from the dataset page, put it in `data/raw/` and run the second command. Compressed and uncompressed files both work.

**Without Kaggle.**

```bash
python scripts/download_data.py --method mirrors
python scripts/prepare_data.py --source mirrors
```

## Integrity

The script compares the SHA-256 of the Kaggle file with `55c16f75120f8976...`, the value published by two of the repositories. A different value gives a warning, not an error, because Kaggle may release a new version. Hashes of every file used here, and of the prepared cohort, are in `artifacts/metadata/dataset_manifest.json`.

## Who is in the modeling cohort

1. Final outcome only: Fully Paid (0) or Charged Off (1). Current, late, grace-period and default-in-progress loans are out.
2. Mature vintages only: both terms up to February 2014, and 36-month loans up to December 2015. By then almost every loan had finished.
3. Positive income and loan amount, and the full feature set available.

| Window | Issued | Loans | Charge-off rate | 60-month share |
|---|---|---|---|---|
| Training | 2012-01 to 2013-06 | 106,728 | 15.96% | 20.7% |
| Validation | 2013-07 to 2013-09 | 37,565 | 15.56% | 27.3% |
| Calibration | 2013-10 to 2013-12 | 43,858 | 15.46% | 27.1% |
| Test | 2014-01 to 2014-02 | 30,818 | 16.23% | 27.2% |
| Later window, 36-month only | 2014-03 to 2015-12 | 423,104 | 14.56% | 0.0% |

## Training modes

| Mode | Development loans |
|---|---|
| `quick` | up to 50,000 |
| `standard` | up to 500,000. **Used here: all 218,969 available** |
| `full` | all |

Samples keep the same share of every month, term and outcome, so vintages and default rates are preserved.

## Three kinds of data

| | Used for | Labels |
|---|---|---|
| Historical loans | Training and evaluation | Yes |
| New applications (your CSV) | Prediction | Never needed |
| Actual outcomes | Monitoring, later | Yes |

Files named `synthetic_*` in `data/samples` are generated for demos and were never used for training. `historical_holdout_1000.csv` holds real test loans with new row IDs and no labels.
