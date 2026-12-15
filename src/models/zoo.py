"""The six algorithms and their search spaces. Training-only imports stay inside functions."""
from __future__ import annotations

from src.features.schema import MONOTONE

MODEL_NAMES = {"logistic_regression": "Logistic Regression", "decision_tree": "Decision Tree",
               "random_forest": "Random Forest", "xgboost": "XGBoost", "lightgbm": "LightGBM",
               "catboost": "CatBoost"}
# 1 = easiest to explain exactly. Used as one small part of model selection.
EXPLAINABILITY = {"logistic_regression": 1.0, "decision_tree": 1.0, "random_forest": 0.5, "xgboost": 0.7,
                  "lightgbm": 0.7, "catboost": 0.7}


def monotone_vector(encoded_names) -> list[int]:
    return [MONOTONE.get(n, 0) for n in encoded_names]


def make_model(key: str, encoded_names, seed: int = 42, n_jobs: int = 2, **params):
    """Build an estimator. Tree models share the same monotone constraints."""
    mono = monotone_vector(encoded_names)
    if key == "logistic_regression":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(**{"max_iter": 400, "solver": "lbfgs", **params})
    if key == "decision_tree":
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(random_state=seed, monotonic_cst=mono, **params)
    if key == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(random_state=seed, n_jobs=n_jobs, monotonic_cst=mono,
                                      **{"n_estimators": 200, **params})
    if key == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(random_state=seed, n_jobs=n_jobs, tree_method="hist", eval_metric="logloss",
                             monotone_constraints=tuple(mono), **params)
    if key == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(random_state=seed, n_jobs=n_jobs, verbose=-1, subsample_freq=1,
                              monotone_constraints=mono, deterministic=True, force_row_wise=True, **params)
    if key == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(random_seed=seed, thread_count=n_jobs, verbose=0, allow_writing_files=False,
                                  monotone_constraints=mono, **params)
    raise KeyError(key)


SEARCH_SPACE = {
    "logistic_regression": {"C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]},
    "decision_tree": {"max_depth": [4, 5, 6, 7, 8, 10], "min_samples_leaf": [50, 100, 200, 400, 800],
                      "ccp_alpha": [0.0, 1e-5, 5e-5, 1e-4]},
    "random_forest": {"max_depth": [8, 10, 12, 14], "min_samples_leaf": [20, 40, 80, 150],
                      "max_features": ["sqrt", 0.2, 0.33], "max_samples": [0.4, 0.7]},
    "xgboost": {"n_estimators": [200, 350, 500, 700], "learning_rate": [0.02, 0.03, 0.05, 0.08],
                "max_depth": [3, 4, 5, 6], "min_child_weight": [1, 10, 30, 80], "subsample": [0.6, 0.8, 1.0],
                "colsample_bytree": [0.5, 0.7, 0.9], "reg_lambda": [1, 5, 20]},
    "lightgbm": {"n_estimators": [200, 350, 500, 700], "learning_rate": [0.02, 0.03, 0.05, 0.08],
                 "num_leaves": [7, 15, 31, 47], "min_child_samples": [50, 150, 400], "subsample": [0.6, 0.8, 1.0],
                 "colsample_bytree": [0.5, 0.7, 0.9], "reg_lambda": [0, 5, 20]},
    "catboost": {"iterations": [300, 500, 700], "learning_rate": [0.03, 0.05, 0.08], "depth": [4, 5, 6],
                 "l2_leaf_reg": [3, 10, 30]},
}
