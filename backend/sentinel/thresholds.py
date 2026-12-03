"""Q25: tuning conf_threshold on the validation split.

A benign flow is a false alarm when the classifier predicts an attack class
with calibrated confidence at or above conf_threshold. We pick the smallest
threshold on a fixed grid whose benign false-alarm rate is at or below the
target (1%), and keep the whole sweep as evidence for the bundle.

The config defaults (conf_threshold 0.80, anomaly_flag 0.99) stay in force
until Person 6's scorecard confirms a better pair; this only records a proposal.
Validation data only: never the test split.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

BENIGN = "BENIGN"
DEFAULT_TARGET_FAR = 0.01
DEFAULT_GRID: tuple[float, ...] = tuple(round(0.50 + 0.01 * i, 2) for i in range(50))  # 0.50 .. 0.99


def _names(labels: Any) -> np.ndarray:
    return np.array([str(getattr(x, "value", x)) for x in labels], dtype=object)


def benign_false_alarm_rate(predicted_labels: Any, confidences: Any, threshold: float) -> float:
    """Share of benign flows flagged as an attack at this threshold."""
    pred = _names(predicted_labels)
    conf = np.asarray(confidences, dtype=np.float64)
    if pred.shape != conf.shape:
        raise ValueError("predicted_labels and confidences must have the same length")
    if conf.size == 0:
        return 0.0
    return float(np.mean((pred != BENIGN) & (conf >= threshold)))


def attack_recall(true_labels: Any, predicted_labels: Any, confidences: Any, threshold: float) -> float:
    """Share of attack flows flagged with the right family at this threshold."""
    true, pred = _names(true_labels), _names(predicted_labels)
    conf = np.asarray(confidences, dtype=np.float64)
    if conf.size == 0:
        return 0.0
    return float(np.mean((pred == true) & (pred != BENIGN) & (conf >= threshold)))


@dataclass(frozen=True)
class ThresholdChoice:
    """The chosen conf_threshold and the evidence behind it."""

    conf_threshold: float
    far: float
    target_far: float
    met_target: bool
    n_benign: int
    recall: float | None = None
    sweep: tuple[tuple[float, float, float | None], ...] = field(default=())  # (threshold, far, recall)

    def as_record(self) -> dict[str, Any]:
        """Plain dict for bundle.json."""
        return {
            "conf_threshold": self.conf_threshold,
            "far": self.far,
            "target_far": self.target_far,
            "met_target": self.met_target,
            "n_benign": self.n_benign,
            "recall": self.recall,
            "sweep": [list(row) for row in self.sweep],
        }


def tune_conf_threshold(
    benign_predicted: Any,
    benign_confidences: Any,
    target_far: float = DEFAULT_TARGET_FAR,
    grid: Sequence[float] = DEFAULT_GRID,
    attack_true: Any = None,
    attack_predicted: Any = None,
    attack_confidences: Any = None,
) -> ThresholdChoice:
    """Smallest grid threshold whose benign false-alarm rate is <= target_far.

    benign_*: the classifier's predicted label and calibrated confidence for
    each BENIGN validation flow. attack_* (optional): the same for attack
    validation flows plus their true labels, to record recall in the sweep.
    If no threshold meets the target, the highest one is returned with
    met_target=False.
    """
    grid = sorted(float(g) for g in grid)
    if not grid:
        raise ValueError("grid must not be empty")
    with_recall = attack_true is not None
    sweep = []
    for thr in grid:
        far = benign_false_alarm_rate(benign_predicted, benign_confidences, thr)
        rec = attack_recall(attack_true, attack_predicted, attack_confidences, thr) if with_recall else None
        sweep.append((thr, far, rec))
    chosen = next((row for row in sweep if row[1] <= target_far), None)
    met = chosen is not None
    if chosen is None:
        chosen = sweep[-1]
    return ThresholdChoice(
        conf_threshold=chosen[0],
        far=chosen[1],
        target_far=target_far,
        met_target=met,
        n_benign=len(np.asarray(benign_confidences)),
        recall=chosen[2],
        sweep=tuple(sweep),
    )
