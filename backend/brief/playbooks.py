"""Defensive playbooks for the Brief module (Q65).

One YAML file per hypothesis lives in ``brief/playbooks/`` (the file name is the
lower-case hypothesis name, e.g. ``port_scan.yaml`` for ``PORT_SCAN``). Each file
has a ``title``, a ``why_it_matters`` sentence and three step lists: ``immediate``,
``hardening`` and ``verify``.

Steps may use only the placeholders in ``ALLOWED_PLACEHOLDERS``. Two checks keep
this safe:

* ``validate_playbook_files`` (used by the tests and CI) fails if a file uses an
  unknown placeholder, a missing section or an empty step list.
* ``fill_playbook`` fails if a placeholder is left unfilled after substitution.

Everything here is deterministic: no clock, no randomness, no I/O after import.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

ALLOWED_PLACEHOLDERS: frozenset[str] = frozenset(
    {"src_ip", "dst_ip", "dst_port", "start", "end", "flow_count", "severity"}
)

HYPOTHESIS_KEYS: tuple[str, ...] = (
    "BRUTE_FORCE",
    "PORT_SCAN",
    "DOS",
    "WEB_ATTACK",
    "BOTNET",
    "EXFILTRATION",
    "LATERAL_MOVEMENT",
    "BENIGN_SCHEDULED_SCAN",
    "BENIGN_BACKUP",
    "BENIGN_UPDATE",
)

PLAYBOOK_DIR: Path = Path(__file__).resolve().parent / "playbooks"

_STEP_SECTIONS: tuple[str, ...] = ("immediate", "hardening", "verify")
_TEXT_SECTIONS: tuple[str, ...] = ("title", "why_it_matters")
_PLACEHOLDER = re.compile(r"\{([^{}]*)\}")


class PlaybookError(ValueError):
    """Raised when a playbook file is invalid or a playbook cannot be filled."""


@dataclass(frozen=True)
class Playbook:
    """A playbook: plain text plus three ordered lists of defensive steps."""

    title: str
    why_it_matters: str
    immediate: tuple[str, ...]
    hardening: tuple[str, ...]
    verify: tuple[str, ...]


def placeholders_in(text: str) -> set[str]:
    """Return the names of all ``{name}`` placeholders used in ``text``."""
    return {match.group(1) for match in _PLACEHOLDER.finditer(text)}


def _texts(playbook: Playbook) -> list[str]:
    """Return every string in a playbook, in a fixed order."""
    return [
        playbook.title,
        playbook.why_it_matters,
        *playbook.immediate,
        *playbook.hardening,
        *playbook.verify,
    ]


def _parse(path: Path) -> Playbook:
    """Read and check one YAML file; raise ``PlaybookError`` if it is invalid."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise PlaybookError(f"{path.name}: top level must be a mapping")
    unknown_keys = set(data) - set(_TEXT_SECTIONS) - set(_STEP_SECTIONS)
    if unknown_keys:
        raise PlaybookError(f"{path.name}: unknown keys {sorted(unknown_keys)}")
    for name in _TEXT_SECTIONS:
        if not isinstance(data.get(name), str) or not data[name].strip():
            raise PlaybookError(f"{path.name}: '{name}' must be a non-empty string")
    for name in _STEP_SECTIONS:
        steps = data.get(name)
        if (
            not isinstance(steps, list)
            or not steps
            or not all(isinstance(s, str) and s.strip() for s in steps)
        ):
            raise PlaybookError(f"{path.name}: '{name}' must be a list of non-empty strings")
    playbook = Playbook(
        title=data["title"],
        why_it_matters=data["why_it_matters"],
        immediate=tuple(data["immediate"]),
        hardening=tuple(data["hardening"]),
        verify=tuple(data["verify"]),
    )
    used = set().union(*(placeholders_in(t) for t in _texts(playbook)))
    unknown = used - ALLOWED_PLACEHOLDERS
    if unknown:
        raise PlaybookError(f"{path.name}: unknown placeholders {sorted(unknown)}")
    return playbook


def validate_playbook_files(directory: Path = PLAYBOOK_DIR) -> dict[str, Playbook]:
    """Check every playbook file and return them keyed by hypothesis name.

    Fails if a file is invalid, if a hypothesis has no file, or if a file does not
    belong to any hypothesis.
    """
    found = {p.stem.upper(): p for p in sorted(directory.glob("*.yaml"))}
    missing = set(HYPOTHESIS_KEYS) - set(found)
    extra = set(found) - set(HYPOTHESIS_KEYS)
    if missing:
        raise PlaybookError(f"missing playbook files for {sorted(missing)}")
    if extra:
        raise PlaybookError(f"playbook files with no hypothesis: {sorted(extra)}")
    return {key: _parse(found[key]) for key in HYPOTHESIS_KEYS}


PLAYBOOKS: dict[str, Playbook] = validate_playbook_files()


def _fill_text(text: str, values: Mapping[str, str], key: str) -> str:
    """Replace each ``{name}`` in ``text`` and fail if any is left over."""

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in values:
            raise PlaybookError(f"{key}: no value for placeholder '{name}'")
        return values[name]

    filled = _PLACEHOLDER.sub(replace, text)
    if "{" in filled or "}" in filled:
        raise PlaybookError(f"{key}: unfilled placeholder left in '{filled}'")
    return filled


def fill_playbook(key: str, ctx: Mapping[str, object]) -> Playbook:
    """Return the playbook for ``key`` with every placeholder filled from ``ctx``.

    ``ctx`` must hold the keys in ``ALLOWED_PLACEHOLDERS``; extra keys are
    ignored. Raises ``PlaybookError`` for an unknown key, a missing value, or a
    value that would leave a placeholder-like ``{...}`` in the text.
    """
    if key not in PLAYBOOKS:
        raise PlaybookError(f"no playbook for '{key}'")
    values = {name: str(ctx[name]) for name in sorted(ALLOWED_PLACEHOLDERS) if name in ctx}
    base = PLAYBOOKS[key]

    def fill_all(items: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(_fill_text(item, values, key) for item in items)

    return Playbook(
        title=_fill_text(base.title, values, key),
        why_it_matters=_fill_text(base.why_it_matters, values, key),
        immediate=fill_all(base.immediate),
        hardening=fill_all(base.hardening),
        verify=fill_all(base.verify),
    )
