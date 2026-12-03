"""Q25: conf_threshold is the smallest grid value with benign false alarms <= 1%."""

import numpy as np
import pytest

from sentinel.thresholds import benign_false_alarm_rate, tune_conf_threshold


def test_false_alarm_rate_counts_attack_predictions_above_threshold():
    pred = ["BENIGN", "DOS", "DOS", "PORT_SCAN"]
    conf = [0.99, 0.70, 0.90, 0.85]
    assert benign_false_alarm_rate(pred, conf, 0.80) == 0.5
    assert benign_false_alarm_rate(pred, conf, 0.95) == 0.0
    assert benign_false_alarm_rate([], [], 0.8) == 0.0


def test_picks_the_smallest_threshold_meeting_the_target():
    # 1,000 benign flows; 30 predicted DOS with confidence 0.60..0.89 (one per 0.01 step).
    pred = ["BENIGN"] * 970 + ["DOS"] * 30
    conf = [0.95] * 970 + [round(0.60 + 0.01 * i, 2) for i in range(30)]
    choice = tune_conf_threshold(pred, conf, target_far=0.01)
    # At 0.80 ten flows (0.80..0.89) are flagged = 1.0%; at 0.79 eleven = 1.1%.
    assert choice.conf_threshold == 0.80
    assert choice.far == pytest.approx(0.010)
    assert choice.met_target and choice.n_benign == 1000
    assert len(choice.sweep) == 50 and choice.as_record()["conf_threshold"] == 0.80


def test_target_not_met_returns_highest_threshold():
    choice = tune_conf_threshold(["DOS"] * 10, [0.999] * 10, grid=[0.5, 0.9])
    assert not choice.met_target and choice.conf_threshold == 0.9 and choice.far == 1.0


def test_recall_is_recorded_when_attack_data_is_given():
    rng = np.random.default_rng(0)
    choice = tune_conf_threshold(
        ["BENIGN"] * 100, rng.uniform(0, 1, 100),
        attack_true=["DOS", "DOS", "BOTNET", "BOTNET"],
        attack_predicted=["DOS", "BENIGN", "BOTNET", "DOS"],
        attack_confidences=[0.9, 0.9, 0.6, 0.9],
    )  # fmt: skip
    assert choice.conf_threshold == 0.50
    assert choice.recall == 0.5  # DOS right at 0.9, BOTNET right at 0.6
