"""Probability calibration fitted on a window the model never saw."""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def expit(z):
    return 1 / (1 + np.exp(-np.asarray(z, dtype=float)))


class IdentityCalibrator:
    method = "none"

    def fit(self, p, y):
        return self

    def predict(self, p):
        return np.asarray(p, dtype=float)


class SigmoidCalibrator:
    """Platt scaling on the log-odds: logit(PD) = a * logit(p) + b.

    Because the map is linear in log-odds, SHAP values in log-odds carry over exactly after scaling by a.
    """
    method = "sigmoid"

    def fit(self, p, y):
        m = LogisticRegression(C=1e6).fit(logit(p).reshape(-1, 1), y)
        self.a_, self.b_ = float(m.coef_[0, 0]), float(m.intercept_[0])
        return self

    def predict(self, p):
        return expit(self.a_ * logit(p) + self.b_)


class IsotonicCalibrator:
    """Monotone step function. Flexible, but creates ties and needs more data."""
    method = "isotonic"

    def fit(self, p, y):
        self.iso_ = IsotonicRegression(y_min=1e-4, y_max=1 - 1e-4, out_of_bounds="clip").fit(p, y)
        return self

    def predict(self, p):
        return self.iso_.predict(np.asarray(p, dtype=float))


CALIBRATORS = {"none": IdentityCalibrator, "sigmoid": SigmoidCalibrator, "isotonic": IsotonicCalibrator}
