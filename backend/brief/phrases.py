"""Plain-language phrases for features and verdicts (Q61).

``FEATURE_PHRASES`` maps each of the 24 canonical features to a phrase for
"high" and for "low". Each phrase is a short noun phrase that finishes the
sentence "The model noticed ..." (see ``docs/style.md``).

Everything is a fixed table: the same input always gives the same text.
"""

from __future__ import annotations

# Order follows the 24 canonical features in the contract.
FEATURE_PHRASES: dict[str, dict[str, str]] = {
    "duration_us": {
        "high": "connections that stayed open for an unusually long time",
        "low": "connections that ended almost at once",
    },
    "fwd_packets": {
        "high": "an unusually large number of packets sent by the source",
        "low": "very few packets sent by the source",
    },
    "bwd_packets": {
        "high": "an unusually large number of replies from the target",
        "low": "very few or no replies from the target",
    },
    "fwd_bytes": {
        "high": "an unusually large amount of data sent by the source",
        "low": "very little data sent by the source",
    },
    "bwd_bytes": {
        "high": "an unusually large amount of data sent back by the target",
        "low": "very little data sent back by the target",
    },
    "fwd_pkt_len_mean": {
        "high": "large packets sent by the source",
        "low": "tiny packets sent by the source",
    },
    "bwd_pkt_len_mean": {
        "high": "large packets sent back by the target",
        "low": "tiny packets sent back by the target",
    },
    "bytes_per_s": {
        "high": "data moving at an unusually fast rate",
        "low": "data moving at an unusually slow rate",
    },
    "packets_per_s": {
        "high": "packets arriving at an unusually fast rate",
        "low": "packets arriving at an unusually slow rate",
    },
    "iat_mean": {
        "high": "long pauses between packets",
        "low": "packets arriving very close together",
    },
    "iat_std": {
        "high": "an uneven rhythm, with packet gaps that vary a lot",
        "low": "a very steady rhythm, with packet gaps that barely vary",
    },
    "iat_max": {
        "high": "at least one very long pause in the connection",
        "low": "no long pauses in the connection",
    },
    "fwd_iat_mean": {
        "high": "long pauses between packets sent by the source",
        "low": "packets from the source sent very close together",
    },
    "syn_count": {
        "high": "an unusually high number of connection attempts",
        "low": "very few connection attempts",
    },
    "rst_count": {
        "high": "an unusually high number of refused or reset connections",
        "low": "almost no refused or reset connections",
    },
    "ack_count": {
        "high": "an unusually high number of acknowledged packets",
        "low": "very few acknowledged packets",
    },
    "psh_count": {
        "high": "an unusually high number of packets asking for immediate delivery",
        "low": "very few packets asking for immediate delivery",
    },
    "fin_count": {
        "high": "an unusually high number of connections being closed",
        "low": "very few connections being closed cleanly",
    },
    "down_up_ratio": {
        "high": "much more data coming back than going out",
        "low": "much more data going out than coming back",
    },
    "avg_pkt_size": {
        "high": "larger packets than usual",
        "low": "smaller packets than usual",
    },
    "init_win_fwd": {
        "high": "a large opening buffer size from the source",
        "low": "a small opening buffer size from the source",
    },
    "init_win_bwd": {
        "high": "a large opening buffer size from the target",
        "low": "a small opening buffer size from the target",
    },
    "dst_port": {
        "high": "a high, uncommon destination port",
        "low": "a low, well-known destination port",
    },
    "protocol": {
        "high": "a less common network protocol",
        "low": "a very common network protocol",
    },
}

# Plain names for the 10 hypothesis labels.
VERDICT_PHRASES: dict[str, str] = {
    "BRUTE_FORCE": "repeated password guessing",
    "PORT_SCAN": "a scan for open ports",
    "DOS": "a flood of traffic meant to overload a service",
    "WEB_ATTACK": "an attack on a web application",
    "BOTNET": "a host taking orders from an outside controller",
    "EXFILTRATION": "data being sent out of the network",
    "LATERAL_MOVEMENT": "an attacker moving from host to host inside the network",
    "BENIGN_SCHEDULED_SCAN": "a planned scan by an approved scanner",
    "BENIGN_BACKUP": "a normal backup transfer",
    "BENIGN_UPDATE": "a normal software update download",
}

_DIRECTIONS: tuple[str, ...] = ("high", "low")


def _format_value(value: float) -> str:
    """Format a number the same way every time (up to 4 significant digits)."""
    return f"{value:.4g}"


def phrase_for(feature: str, direction: str, value: float | None = None) -> str:
    """Return the plain-language phrase for a feature that is high or low.

    ``direction`` is ``"high"`` or ``"low"``. If ``value`` is given, it is added
    in brackets, for example ``"... (about 1500)"``. Raises ``ValueError`` for an
    unknown feature or direction.
    """
    if direction not in _DIRECTIONS:
        raise ValueError(f"direction must be 'high' or 'low', not '{direction}'")
    if feature not in FEATURE_PHRASES:
        raise ValueError(f"no phrase for feature '{feature}'")
    text = FEATURE_PHRASES[feature][direction]
    if value is None:
        return text
    return f"{text} (about {_format_value(value)})"


def verdict_phrase(label: str) -> str:
    """Return the plain name for a hypothesis label such as ``PORT_SCAN``.

    Raises ``ValueError`` for an unknown label.
    """
    if label not in VERDICT_PHRASES:
        raise ValueError(f"no phrase for label '{label}'")
    return VERDICT_PHRASES[label]
