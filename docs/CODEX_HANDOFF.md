# Codex handoff

> Archived baseline from the supplied project. See [current verification and limitations](VERIFICATION.md) for independent checks, data access and release status.

The project is complete and tested. Your job is to verify it, publish it and deploy it. **Do not redesign the interface, retrain the model or rewrite working modules.** The approved look is in `assets/screenshots/` and `docs/UI_DESIGN_GUIDE.md`.

## 1. Set up

```bash
unzip CreditWise_AI_Complete_Project.zip && cd CreditWise-AI
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
```

## 2. Verify

```bash
ruff check .
python -m pytest
```

Expect 137 passed and 2 skipped. The two skipped tests need the raw historical loans, which are not in the ZIP.

- [ ] `app.py` is at the top level and there is no `pages/` folder.
- [ ] `artifacts/metadata/model_metadata.json` shows version `catboost-20261215.1357`. The tests check every artifact's SHA-256.
- [ ] `artifacts/metadata/dataset_manifest.json` shows 2,260,668 loans and 642,073 in the cohort.

What the tests cover: the form, CSV and API give the same prediction (`test_api.py`), financial formulas (`test_finance_and_policy.py`), what-if uses the production model (same file), optimization limits against brute force (`test_optimization.py`), and the app's state (`test_app.py`).

## 3. Check the app by eye

Run `streamlit run app.py` and compare with `assets/screenshots/`.

- [ ] Centered title, blue waves, no sidebar, no login.
- [ ] Predict Credit Risk with the default values gives 10.5%, Medium.
- [ ] What-If with a $12,000 loan gives 8.1%.
- [ ] CSV mode: Use demo data, Analyze Customers, then Optimize Portfolio.
- [ ] The PDF and Excel downloads open.
- [ ] The layout works on a phone-width window.

## 4. Fix only what is broken

If you change code, run the tests again. If a dependency cannot be installed, change as few pins as possible. Do not change `scikit-learn`, `catboost` or `numpy` without retraining.

## 5. Check for secrets and large files

```bash
git init -b main && git add .
git diff --cached --name-only | grep -E '(^|/)\.env$|kaggle.json|secrets.toml|data/(raw|interim|processed)/.+' | grep -v .gitkeep   # expect nothing
git diff --cached --name-only | xargs -I{} find {} -size +25M                                                                # expect nothing
```

## 6. Publish

Ask the owner for the repository name and whether it should be public. Then commit, create the repository, push to `main` and confirm that the **CI** workflow passes.

## 7. Deploy

Follow `docs/DEPLOYMENT_GUIDE.md`. Use Python 3.13 and `app.py`. No secrets are needed. The owner signs in to Streamlit Community Cloud.

## 8. Verify the live app

- [ ] Opens in a private browser window without login.
- [ ] The default prediction is 10.5%, the same as locally.
- [ ] The 1,000-customer demo, optimization and a PDF download work.
- [ ] The notice about confidential data is visible.

## 9. Report back

Give the owner the repository link, the live link, the test counts and anything you changed. Add the live link to the top of `README.md`.

## Optional: train on the original Kaggle file

This build could not reach Kaggle (see `docs/DATASET_GUIDE.md`). With the owner's Kaggle token, follow **Retrain** in the README. Results should be very close. If they are not, investigate before replacing the artifacts, and update the numbers in the docs.
