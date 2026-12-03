"""Q25: the anomaly detector.

An Isolation Forest trained on BENIGN training flows only, with the same
log + scale transform as the classifier (features.make_preprocessor, or the
classifier's own fitted preprocessor when one is passed in).

The anomaly score is the empirical CDF of the forest's raw score over the
benign VALIDATION flows (ruling 13):
    score(x) = share of benign validation flows whose raw score is <= raw(x)
so 0.99 means "more unusual than 99% of benign validation flows". The sorted
reference scores are stored with the detector, so the bundle carries them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline

from .features import CANONICAL_FEATURES, make_preprocessor, to_matrix

DEFAULT_SEED = 2026  # global_seed


class EmpiricalCDF:
    """Share of reference values at or below a value; monotone, in [0, 1]."""

    def __init__(self, reference: Any) -> None:
        ref = np.sort(np.asarray(reference, dtype=np.float64).ravel())
        if ref.size == 0:
            raise ValueError("EmpiricalCDF needs at least one reference value")
        if not np.all(np.isfinite(ref)):
            raise ValueError("reference values must be finite")
        self.reference = ref

    def __call__(self, values: Any) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        return np.searchsorted(self.reference, values, side="right") / self.reference.size


class AnomalyDetector:
    """Isolation Forest plus the empirical-CDF score."""

    def __init__(
        self,
        preprocessor: Pipeline,
        forest: IsolationForest,
        cdf: EmpiricalCDF,
        feature_names: Sequence[str] = CANONICAL_FEATURES,
    ) -> None:
        self.preprocessor = preprocessor
        self.forest = forest
        self.cdf = cdf
        self.feature_names = tuple(feature_names)

    @classmethod
    def fit(
        cls,
        benign_train: Any,
        benign_val: Any,
        feature_names: Sequence[str] = CANONICAL_FEATURES,
        seed: int = DEFAULT_SEED,
        n_estimators: int = 200,
        preprocessor: Pipeline | None = None,
    ) -> AnomalyDetector:
        """Train on benign training flows; calibrate the score on benign validation flows.

        preprocessor: the classifier's already-fitted log + scale step, so both
        models see the same transform. Without one, a fresh one is fitted on
        benign_train.
        """
        x_train = to_matrix(benign_train, feature_names)
        x_val = to_matrix(benign_val, feature_names)
        if len(x_train) == 0 or len(x_val) == 0:
            raise ValueError("need benign training and validation flows")
        if preprocessor is None:
            preprocessor = clone(make_preprocessor(feature_names)).fit(x_train)
        forest = IsolationForest(n_estimators=n_estimators, random_state=seed, n_jobs=1)
        forest.fit(preprocessor.transform(x_train))
        detector = cls(preprocessor, forest, EmpiricalCDF([0.0]), feature_names)
        detector.cdf = EmpiricalCDF(detector.raw_score(x_val))
        return detector

    def raw_score(self, data: Any) -> np.ndarray:
        """Isolation Forest raw score; higher means more unusual."""
        x = to_matrix(data, self.feature_names)
        if len(x) == 0:
            return np.empty(0)
        return -self.forest.score_samples(self.preprocessor.transform(x))

    def score(self, data: Any) -> np.ndarray:
        """Anomaly score in [0, 1]: empirical CDF on benign validation flows."""
        return self.cdf(self.raw_score(data))

    def flags(self, data: Any, anomaly_flag: float = 0.99) -> np.ndarray:
        """True where the score is at or above anomaly_flag (detection.anomaly_flag)."""
        return self.score(data) >= anomaly_flag

    @property
    def reference_scores(self) -> np.ndarray:
        """Sorted raw scores of the benign validation flows (stored in the bundle)."""
        return self.cdf.reference
