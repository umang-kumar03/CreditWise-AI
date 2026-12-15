# Deployment guide

## Streamlit Community Cloud

1. Push this folder to a GitHub repository with `app.py` at the top level.
2. At https://share.streamlit.io choose **Create app** and select the repository, the branch and `app.py`.
3. In **Advanced settings** choose Python **3.13**. The model files were made with 3.13 and the pinned packages. Python 3.12 should also work but was not tested.
4. Deploy. No secrets are needed.

`requirements.txt` has only what the app needs. `packages.txt` installs `libgomp1`, a system library used by machine learning packages.

**Check the live app:** predict one customer, use the 1,000-customer demo, optimize, download a PDF and open Model Evaluation.

## Docker

```bash
docker compose up --build      # API on 8000, app on 8501
docker run -p 8000:8000 $(docker build -q .)
```

The Docker files were written but not built here, because Docker was not available.

## Size

Model files are under 0.1 MB and all artifacts about 1.3 MB, so Git LFS is not needed. Raw data is ignored by Git. If a retrained Random Forest grows past 50 MB, attach it to a GitHub release, and download it and check its SHA-256 before loading.

## After retraining

1. Run `scripts/build_artifacts.py`, then `scripts/evaluate_models.py` and the tests.
2. If the winner is not CatBoost, add its package to `requirements.txt`: `xgboost-cpu`, `lightgbm`, or `shap` for Random Forest and Decision Tree.
3. Commit `artifacts/`, `data/samples`, `data/templates` and `powerbi/data` together.

Changing the version of scikit-learn, CatBoost or NumPy can break saved model files. Retrain after an upgrade.

## If something goes wrong

| Message | Fix |
|---|---|
| Prediction is switched off, missing model file | Commit `artifacts/models`, `artifacts/preprocessing` and `artifacts/calibration` |
| Does not match its recorded checksum | The file changed in transit. Check that Git did not convert line endings. `.gitattributes` prevents this |
| Trained with a different feature schema | `schema.py` changed. Retrain |

## Privacy

The public demo has no login. Keep the notice that tells visitors not to upload real customer data. Uploads stay in the visitor's session memory and are not saved by the app.
