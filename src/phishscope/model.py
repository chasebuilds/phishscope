"""Calibrated gradient boosting plus a logistic-regression baseline, on lexical features."""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .features import feature_names, featurize


def _signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def make_hgb(seed: int = 0) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=250, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0,
        early_stopping=False, random_state=seed,
    )


def make_logreg():
    return make_pipeline(
        FunctionTransformer(_signed_log1p), StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)
    )


@dataclass
class PhishModel:
    """HGB scored through a calibration map fitted on a held-out fold.

    Both a sigmoid (Platt, on the log-odds) and an isotonic map are fitted; ``method`` picks the
    one ``proba`` uses. Sigmoid is the default: it keeps the ranking without ties.
    """

    mode: str = "host"
    method: str = "sigmoid"
    hgb: HistGradientBoostingClassifier | None = None
    iso: IsotonicRegression | None = None
    platt: LogisticRegression | None = None
    baseline: object | None = None
    reference: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    @property
    def names(self) -> list[str]:
        return feature_names(self.mode)

    def fit(self, X_fit, y_fit, X_cal, y_cal, seed: int = 0) -> PhishModel:
        self.hgb = make_hgb(seed).fit(X_fit, y_fit)
        raw = self.hgb.predict_proba(X_cal)[:, 1]
        self.iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(raw, y_cal)
        self.platt = LogisticRegression(C=1e4).fit(_logit(raw)[:, None], y_cal)
        self.baseline = make_logreg().fit(X_fit, y_fit)
        self.reference = np.median(X_fit, axis=0).astype(np.float32)
        return self

    def raw_proba(self, X) -> np.ndarray:
        return self.hgb.predict_proba(X)[:, 1]

    def proba(self, X, method: str | None = None) -> np.ndarray:
        raw = self.raw_proba(X)
        if (method or self.method) == "isotonic":
            return self.iso.predict(raw)
        return self.platt.predict_proba(_logit(raw)[:, None])[:, 1]

    def baseline_proba(self, X) -> np.ndarray:
        return self.baseline.predict_proba(X)[:, 1]

    def score_urls(self, urls) -> np.ndarray:
        return self.proba(featurize(urls, self.mode))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> PhishModel:
        # Only load model files you trained yourself: pickle runs code on load.
        with open(path, "rb") as f:
            return pickle.load(f)
