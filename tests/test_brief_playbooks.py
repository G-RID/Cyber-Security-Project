"""Tests for the Brief playbooks (Q65)."""

from __future__ import annotations

import re

import pytest

from brief.playbooks import (
    ALLOWED_PLACEHOLDERS,
    HYPOTHESIS_KEYS,
    PLAYBOOK_DIR,
    PLAYBOOKS,
    PlaybookError,
    fill_playbook,
    placeholders_in,
    validate_playbook_files,
)

CTX = {
    "src_ip": "10.0.0.5",
    "dst_ip": "10.0.0.9",
    "dst_port": 22,
    "start": "2026-01-01T10:00:00Z",
    "end": "2026-01-01T10:05:00Z",
    "flow_count": 120,
    "severity": "HIGH",
}

# Words that must never appear: playbooks are defensive only.
OFFENSIVE = re.compile(
    r"exploit|payload|reverse shell|metasploit|nmap -|hydra|crack|ddos tool|sqlmap",
    re.IGNORECASE,
)


def _all_text(playbook) -> list[str]:
    return [
        playbook.title,
        playbook.why_it_matters,
        *playbook.immediate,
        *playbook.hardening,
        *playbook.verify,
    ]


def test_ten_playbooks_one_per_hypothesis() -> None:
    assert set(PLAYBOOKS) == set(HYPOTHESIS_KEYS)
    assert len(PLAYBOOKS) == 10


def test_file_names_are_lower_case_hypothesis_names() -> None:
    names = {p.stem for p in PLAYBOOK_DIR.glob("*.yaml")}
    assert names == {k.lower() for k in HYPOTHESIS_KEYS}


def test_validator_accepts_shipped_files() -> None:
    assert validate_playbook_files() == PLAYBOOKS


@pytest.mark.parametrize("key", HYPOTHESIS_KEYS)
def test_only_allowed_placeholders(key: str) -> None:
    used = set().union(*(placeholders_in(t) for t in _all_text(PLAYBOOKS[key])))
    assert used <= ALLOWED_PLACEHOLDERS


@pytest.mark.parametrize("key", HYPOTHESIS_KEYS)
def test_fill_leaves_nothing_unfilled(key: str) -> None:
    filled = fill_playbook(key, CTX)
    for text in _all_text(filled):
        assert "{" not in text and "}" not in text and "$" not in text


@pytest.mark.parametrize("key", HYPOTHESIS_KEYS)
def test_defensive_only(key: str) -> None:
    for text in _all_text(PLAYBOOKS[key]):
        assert not OFFENSIVE.search(text), text


@pytest.mark.parametrize("key", HYPOTHESIS_KEYS)
def test_fill_is_deterministic(key: str) -> None:
    assert fill_playbook(key, CTX) == fill_playbook(key, CTX)


def test_values_are_substituted() -> None:
    filled = fill_playbook("PORT_SCAN", CTX)
    assert "10.0.0.5" in filled.immediate[0]


def test_benign_playbooks_mention_allowlist() -> None:
    for key in ("BENIGN_SCHEDULED_SCAN", "BENIGN_BACKUP", "BENIGN_UPDATE"):
        assert any("allowlist" in s for s in PLAYBOOKS[key].hardening)
        assert any("Record the case" in s for s in PLAYBOOKS[key].immediate)


def test_missing_value_fails() -> None:
    ctx = {k: v for k, v in CTX.items() if k != "dst_port"}
    with pytest.raises(PlaybookError):
        fill_playbook("BRUTE_FORCE", ctx)


def test_value_with_braces_fails() -> None:
    with pytest.raises(PlaybookError):
        fill_playbook("PORT_SCAN", {**CTX, "src_ip": "{src_ip}"})


def test_unknown_key_fails() -> None:
    with pytest.raises(PlaybookError):
        fill_playbook("NOT_A_HYPOTHESIS", CTX)


def test_validator_rejects_unknown_placeholder(tmp_path) -> None:
    for key in HYPOTHESIS_KEYS:
        text = (PLAYBOOK_DIR / f"{key.lower()}.yaml").read_text(encoding="utf-8")
        if key == "DOS":
            text = text.replace("{src_ip}", "{port}", 1)
        (tmp_path / f"{key.lower()}.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(PlaybookError, match="unknown placeholders"):
        validate_playbook_files(tmp_path)


def test_validator_rejects_missing_file(tmp_path) -> None:
    with pytest.raises(PlaybookError, match="missing"):
        validate_playbook_files(tmp_path)
