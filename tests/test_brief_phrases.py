"""Tests for the Brief phrase dictionary (Q61)."""

from __future__ import annotations

import re

import pytest

from brief.phrases import FEATURE_PHRASES, VERDICT_PHRASES, phrase_for, verdict_phrase

# Replace these two lists with `from contracts import CANONICAL_FEATURES, HYPOTHESES`
# once Person 1 pushes the contracts (Q1).
try:
    from contracts import CANONICAL_FEATURES, HYPOTHESES
except ImportError:
    CANONICAL_FEATURES = [
        "duration_us", "fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes",
        "fwd_pkt_len_mean", "bwd_pkt_len_mean", "bytes_per_s", "packets_per_s",
        "iat_mean", "iat_std", "iat_max", "fwd_iat_mean", "syn_count", "rst_count",
        "ack_count", "psh_count", "fin_count", "down_up_ratio", "avg_pkt_size",
        "init_win_fwd", "init_win_bwd", "dst_port", "protocol",
    ]  # fmt: skip
    HYPOTHESES = [
        "BRUTE_FORCE", "PORT_SCAN", "DOS", "WEB_ATTACK", "BOTNET", "EXFILTRATION",
        "LATERAL_MOVEMENT", "BENIGN_SCHEDULED_SCAN", "BENIGN_BACKUP", "BENIGN_UPDATE",
    ]  # fmt: skip


def test_there_are_24_features_and_10_hypotheses() -> None:
    assert len(CANONICAL_FEATURES) == 24
    assert len(HYPOTHESES) == 10


@pytest.mark.parametrize("feature", list(CANONICAL_FEATURES))
def test_every_feature_has_high_and_low(feature: str) -> None:
    assert feature in FEATURE_PHRASES
    for direction in ("high", "low"):
        assert phrase_for(feature, direction).strip()


def test_no_extra_features() -> None:
    assert set(FEATURE_PHRASES) == set(CANONICAL_FEATURES)


@pytest.mark.parametrize("label", list(HYPOTHESES))
def test_every_hypothesis_has_a_verdict_phrase(label: str) -> None:
    assert verdict_phrase(label).strip()


def test_no_extra_verdicts() -> None:
    assert set(VERDICT_PHRASES) == set(HYPOTHESES)


def test_spec_example() -> None:
    assert phrase_for("syn_count", "high") == "an unusually high number of connection attempts"


def test_value_is_formatted_the_same_way_each_time() -> None:
    assert phrase_for("syn_count", "high", 1500.0).endswith("(about 1500)")
    assert phrase_for("syn_count", "high", 0.123456).endswith("(about 0.1235)")
    assert phrase_for("syn_count", "high", 3) == phrase_for("syn_count", "high", 3)


def test_phrases_are_clean_text() -> None:
    texts = [p for d in FEATURE_PHRASES.values() for p in d.values()]
    texts += list(VERDICT_PHRASES.values())
    for text in texts:
        assert not re.search(r"[{}$]", text), text
        assert not text.endswith("."), text
        assert len(text.split()) <= 15, text


def test_unknown_inputs_fail() -> None:
    with pytest.raises(ValueError):
        phrase_for("not_a_feature", "high")
    with pytest.raises(ValueError):
        phrase_for("syn_count", "medium")
    with pytest.raises(ValueError):
        verdict_phrase("NOPE")
