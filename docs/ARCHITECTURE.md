# Architecture

## Two halves

**Offline (your computer or Colab)**

```
scripts/download_data.py -> data/raw
scripts/prepare_data.py  -> data/interim/lending_club.duckdb, data/processed/cohort.parquet
scripts/train_models.py  -> artifacts/models, preprocessing, calibration, metrics
scripts/build_artifacts.py -> artifacts/eda, plots, metadata, data/samples, powerbi/data
scripts/evaluate_models.py -> checks the saved model against the reported metrics
```

**Online (Streamlit or FastAPI)**

```
input -> validate -> features -> saved preprocessor -> model -> calibrator -> PD
PD + assumptions -> finance -> policy -> explanation, portfolio, optimization, stress, reports
```

The online half reads only `artifacts/` and `data/samples`. It never trains and never needs the raw data.

## Where things live

| Folder | Job |
|---|---|
| `src/features/schema.py` | The one list of inputs, limits, labels and aliases. The form, CSV template, API and training all read it |
| `src/inference/assessment.py` | The one path from input to decision |
| `src/data`, `src/preprocessing`, `src/models`, `src/calibration`, `src/evaluation` | Training side |
| `src/finance`, `src/policies`, `src/optimization`, `src/portfolio`, `src/monitoring`, `src/explainability`, `src/reporting` | Decision side |
| `ui/` | Streamlit display code. No scoring or financial logic |
| `api/` | HTTP layer. No scoring or financial logic |

## Design choices

- **PD is stored, dollars are recomputed.** Changing a financial assumption updates profit without touching the prediction.
- **Stale results are hidden.** If an input, file, mapping, policy or assumption changes, results that depended on it disappear or are recalculated.
- **Sections load when opened.** Closed expanders run no code, which keeps the page fast.
- **Artifacts are checked.** The model files must match their SHA-256 and the current feature schema. Otherwise prediction is switched off.
- **Uploads stay private.** They live in the visitor's session, never in a shared cache or on disk.

## Safety notes

- Model files use `joblib`, which can run code when loaded. Only load artifacts you made or trust.
- Text in exported spreadsheets is escaped so it cannot run as a formula.
- The API has no login or rate limit. Add both before exposing it.
