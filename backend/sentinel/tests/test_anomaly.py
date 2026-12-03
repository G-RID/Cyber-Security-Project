"""Q25: the anomaly score is monotone and flags about 1% of benign flows at 0.99."""

import numpy as np
import pytest

from sentinel.anomaly import AnomalyDetector, EmpiricalCDF
from sentinel.features import CANONICAL_FEATURES, make_preprocessor, to_matrix

N_FEATURES = len(CANONICAL_FEATURES)


def _benign(rng, n):
    """Log-normal flows: positive, heavy-tailed, like real flow features."""
    x = rng.lognormal(mean=3.0, sigma=0.6, size=(n, N_FEATURES))
    x[:, CANONICAL_FEATURES.index("dst_port")] = rng.choice([53, 80, 443], n)
    x[:, CANONICAL_FEATURES.index("protocol")] = 6
    return x


@pytest.fixture(scope="module")
def detector_and_data():
    rng = np.random.default_rng(2026)
    train, val, holdout = _benign(rng, 4000), _benign(rng, 4000), _benign(rng, 4000)
    weird = _benign(rng, 200) * 80.0  # far outside the benign range
    det = AnomalyDetector.fit(train, val, seed=2026, n_estimators=100)
    return det, val, holdout, weird


def test_empirical_cdf_values():
    cdf = EmpiricalCDF([3.0, 1.0, 2.0, 4.0])
    assert list(cdf([0.5, 1.0, 2.5, 4.0, 9.0])) == [0.0, 0.25, 0.5, 1.0, 1.0]
    with pytest.raises(ValueError):
        EmpiricalCDF([])


def test_score_is_monotone_in_the_raw_score(detector_and_data):
    det, _, holdout, weird = detector_and_data
    data = np.vstack([holdout, weird])
    raw, score = det.raw_score(data), det.score(data)
    order = np.argsort(raw, kind="stable")
    assert np.all(np.diff(score[order]) >= 0)
    assert score.min() >= 0.0 and score.max() <= 1.0


def test_about_one_percent_of_benign_is_flagged(detector_and_data):
    det, val, holdout, _ = detector_and_data
    assert det.flags(val, 0.99).mean() == pytest.approx(0.01, abs=0.002)
    assert 0.003 <= det.flags(holdout, 0.99).mean() <= 0.03


def test_unusual_flows_score_high(detector_and_data):
    det, _, _, weird = detector_and_data
    assert det.flags(weird, 0.99).mean() > 0.9


def test_reference_scores_are_sorted_benign_validation_scores(detector_and_data):
    det, val, _, _ = detector_and_data
    assert np.array_equal(det.reference_scores, np.sort(det.raw_score(val)))


def test_same_seed_same_scores(detector_and_data):
    det, val, holdout, _ = detector_and_data
    rng = np.random.default_rng(2026)
    train = _benign(rng, 4000)
    again = AnomalyDetector.fit(train, _benign(rng, 4000), seed=2026, n_estimators=100)
    assert np.array_equal(again.score(holdout), det.score(holdout))


def test_preprocessor_logs_magnitudes_but_not_port_or_protocol():
    x = np.zeros((2, N_FEATURES))
    x[:, 0] = [0.0, np.e - 1]  # duration_us
    x[:, CANONICAL_FEATURES.index("init_win_fwd")] = [-1.0, 1.0]
    x[:, CANONICAL_FEATURES.index("dst_port")] = [22.0, 443.0]
    logged = make_preprocessor().named_steps["log"].transform(x)
    assert logged[1, 0] == pytest.approx(1.0)
    assert logged[0, CANONICAL_FEATURES.index("init_win_fwd")] == pytest.approx(-np.log(2))
    assert list(logged[:, CANONICAL_FEATURES.index("dst_port")]) == [22.0, 443.0]


def test_to_matrix_reads_events_and_dataframes():
    pd = pytest.importorskip("pandas")
    row = {f: float(i) for i, f in enumerate(CANONICAL_FEATURES)}

    class E:
        features = row

    assert to_matrix([E()]).tolist() == [list(row.values())]
    assert to_matrix(pd.DataFrame([row])).tolist() == [list(row.values())]
    with pytest.raises(KeyError):
        to_matrix(pd.DataFrame([{"duration_us": 1.0}]))
