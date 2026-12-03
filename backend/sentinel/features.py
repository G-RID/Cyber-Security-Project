"""Shared feature handling for the Sentinel models (used by Q24, Q25, Q26, Q27).

The transform lives inside the model pipeline (ruling 11), so the fitted
scaler travels with the model bundle:
    signed log1p on every feature except dst_port and protocol, then StandardScaler.
Signed log1p (sign(x) * log(1 + |x|)) is safe for the -1 that CICFlowMeter
writes into init_win_fwd / init_win_bwd.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

try:  # the real list once Person 1 publishes contracts (Q1)
    from contracts import CANONICAL_FEATURES
except ImportError:  # temporary copy of Supporting Document 3.3, same order
    CANONICAL_FEATURES = (
        "duration_us", "fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes",
        "fwd_pkt_len_mean", "bwd_pkt_len_mean", "bytes_per_s", "packets_per_s",
        "iat_mean", "iat_std", "iat_max", "fwd_iat_mean", "syn_count",
        "rst_count", "ack_count", "psh_count", "fin_count", "down_up_ratio",
        "avg_pkt_size", "init_win_fwd", "init_win_bwd", "dst_port", "protocol",
    )  # fmt: skip

# Identifiers rather than magnitudes: scaled, but not log-transformed.
NOT_LOGGED = frozenset({"dst_port", "protocol"})


def _signed_log1p_columns(x: np.ndarray, mask: tuple[bool, ...]) -> np.ndarray:
    """signed log1p on the columns where mask is True (module level so joblib can pickle it)."""
    x = np.array(x, dtype=np.float64, copy=True)
    cols = np.asarray(mask, dtype=bool)
    x[:, cols] = np.sign(x[:, cols]) * np.log1p(np.abs(x[:, cols]))
    return x


def make_preprocessor(feature_names: Sequence[str] = CANONICAL_FEATURES) -> Pipeline:
    """Unfitted log + scale pipeline for the given feature order."""
    mask = tuple(name not in NOT_LOGGED for name in feature_names)
    return Pipeline(
        [
            ("log", FunctionTransformer(_signed_log1p_columns, kw_args={"mask": mask})),
            ("scale", StandardScaler()),
        ]
    )


def to_matrix(data: Any, feature_names: Sequence[str] = CANONICAL_FEATURES) -> np.ndarray:
    """Feature matrix (float64, one row per flow) from a DataFrame, an array or Events.

    A DataFrame is read by column name; a list of objects with a `features`
    mapping (contracts.Event) is read key by key; an array is used as is.
    """
    if isinstance(data, pd.DataFrame):
        missing = [f for f in feature_names if f not in data.columns]
        if missing:
            raise KeyError(f"missing feature columns: {missing}")
        return data.loc[:, list(feature_names)].to_numpy(dtype=np.float64)
    if isinstance(data, np.ndarray):
        if data.ndim != 2 or data.shape[1] != len(feature_names):
            raise ValueError(f"expected shape (n, {len(feature_names)}), got {data.shape}")
        return data.astype(np.float64, copy=False)
    rows = list(data)
    if not rows:
        return np.empty((0, len(feature_names)), dtype=np.float64)
    return np.array([[e.features[f] for f in feature_names] for e in rows], dtype=np.float64)
