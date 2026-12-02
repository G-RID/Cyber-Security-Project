"""Synthetic fixture dataset (Q17).

Makes fake flow data in the same shape as the cleaned CICIDS2017 frame:
one row per flow, columns = ts, src_ip, src_port, dst_ip, dst_port, protocol,
the other canonical features, and label (AttackFamily name).
Deterministic: same seed -> same frame.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:  # use the real contract once Person 1 publishes it
    from contracts import CANONICAL_FEATURES
except ImportError:  # temporary copy of Supporting Doc 3.3
    CANONICAL_FEATURES = (
        "duration_us", "fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes",
        "fwd_pkt_len_mean", "bwd_pkt_len_mean", "bytes_per_s", "packets_per_s",
        "iat_mean", "iat_std", "iat_max", "fwd_iat_mean", "syn_count",
        "rst_count", "ack_count", "psh_count", "fin_count", "down_up_ratio",
        "avg_pkt_size", "init_win_fwd", "init_win_bwd", "dst_port", "protocol",
    )

T0 = 1_499_068_800.0  # 2017-07-03 08:00 UTC, event time in seconds
DAY_S = 8 * 3600.0
INTERNAL = "192.168.10."
ATTACKER = "205.174.165.73"
SCANNER_IP = INTERNAL + "50"   # allowlisted scanner (benign)
BACKUP_SRC = INTERNAL + "60"   # allowlisted backup (benign)
BACKUP_DST = INTERNAL + "200"
FAMILIES = ("BRUTE_FORCE", "PORT_SCAN", "DOS", "WEB_ATTACK", "BOTNET")

# per family: (dst_port choices, duration_us median, fwd_packets median,
#              fwd_bytes median, syn rate, burst length in seconds)
_PROFILE = {
    "BENIGN":      dict(ports=[80, 443, 53, 22, 8080, 445], dur=2e5, fp=8, fb=900, syn=1.0, rst=0.1),
    "BRUTE_FORCE": dict(ports=[21, 22], dur=4e6, fp=12, fb=500, syn=1.0, rst=0.3),
    "PORT_SCAN":   dict(ports=None, dur=5e4, fp=2, fb=90, syn=1.0, rst=1.0),
    "DOS":         dict(ports=[80], dur=8e6, fp=6, fb=400, syn=1.0, rst=0.2),
    "WEB_ATTACK":  dict(ports=[80, 8080], dur=3e5, fp=9, fb=1100, syn=1.0, rst=0.1),
    "BOTNET":      dict(ports=[8080, 443], dur=1.5e5, fp=4, fb=250, syn=1.0, rst=0.1),
}


def _ln(rng, median, n, sigma=0.9):
    """Log-normal samples; sigma 0.9 gives overlapping tails between families."""
    return rng.lognormal(np.log(median), sigma, n)


def _flows(rng, label, n, ts, src_ips, dst_ips, src_port_fn=None):
    p = _PROFILE[label]
    fwd_p = np.maximum(1, np.round(_ln(rng, p["fp"], n))).astype(float)
    bwd_p = np.maximum(0, np.round(_ln(rng, max(p["fp"] * 0.7, 0.5), n))).astype(float)
    dur = _ln(rng, p["dur"], n)
    fwd_b = _ln(rng, p["fb"], n)
    bwd_b = _ln(rng, p["fb"] * 1.5, n)
    tot_p = fwd_p + bwd_p
    dur_s = np.maximum(dur / 1e6, 1e-6)
    ports = (rng.integers(1, 65535, n) if p["ports"] is None
             else rng.choice(p["ports"], n))
    df = pd.DataFrame({
        "ts": ts,
        "src_ip": src_ips,
        "src_port": rng.integers(1024, 65535, n),
        "dst_ip": dst_ips,
        "dst_port": ports,
        "protocol": np.where(rng.random(n) < 0.92, 6, 17),
        "duration_us": dur,
        "fwd_packets": fwd_p,
        "bwd_packets": bwd_p,
        "fwd_bytes": fwd_b,
        "bwd_bytes": bwd_b,
        "fwd_pkt_len_mean": fwd_b / fwd_p,
        "bwd_pkt_len_mean": np.where(bwd_p > 0, bwd_b / np.maximum(bwd_p, 1), 0.0),
        "bytes_per_s": (fwd_b + bwd_b) / dur_s,
        "packets_per_s": tot_p / dur_s,
        "iat_mean": dur / np.maximum(tot_p, 1),
        "iat_std": _ln(rng, dur / 10, n),
        "iat_max": dur * rng.uniform(0.3, 0.9, n),
        "fwd_iat_mean": dur / fwd_p,
        "syn_count": rng.binomial(2, 0.5 * p["syn"], n).astype(float),
        "rst_count": rng.binomial(1, min(p["rst"], 1.0), n).astype(float),
        "ack_count": np.maximum(0, tot_p - rng.integers(0, 3, n)),
        "psh_count": rng.binomial(np.maximum(fwd_p, 1).astype(int), 0.3).astype(float),
        "fin_count": rng.binomial(2, 0.4, n).astype(float),
        "down_up_ratio": np.round(bwd_b / np.maximum(fwd_b, 1)),
        "avg_pkt_size": (fwd_b + bwd_b) / np.maximum(tot_p, 1),
        "init_win_fwd": rng.choice([-1, 229, 8192, 29200, 65535], n).astype(float),
        "init_win_bwd": rng.choice([-1, 229, 235, 8192, 28960], n).astype(float),
        "label": label,
    })
    return df


def make_fixture_dataset(seed: int = 2026, n_benign: int = 3000,
                         families: tuple = FAMILIES) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []

    # benign background across the whole span; internal hosts talking to each other/outside
    ts = np.sort(rng.uniform(T0, T0 + DAY_S, n_benign))
    src = [INTERNAL + str(i) for i in rng.integers(10, 40, n_benign)]
    dst = [INTERNAL + str(i) if rng.random() < 0.4 else f"172.217.{rng.integers(0, 255)}.{rng.integers(1, 255)}"
           for i in rng.integers(100, 130, n_benign)]
    parts.append(_flows(rng, "BENIGN", n_benign, ts, src, dst))

    # allowlisted benign look-alikes so Inquest has benign cases
    n_scan = 120
    sc = _flows(rng, "PORT_SCAN", n_scan, np.sort(rng.uniform(T0 + 600, T0 + 1200, n_scan)),
                [SCANNER_IP] * n_scan, [INTERNAL + str(i) for i in rng.integers(10, 40, n_scan)])
    sc["label"] = "BENIGN"
    parts.append(sc)
    n_bk = 60
    bk = _flows(rng, "BENIGN", n_bk, np.sort(rng.uniform(T0 + 3000, T0 + 3600, n_bk)),
                [BACKUP_SRC] * n_bk, [BACKUP_DST] * n_bk)
    bk["dst_port"] = 445
    bk["fwd_bytes"] = _ln(rng, 5e6, n_bk, 0.4)
    bk["label"] = "BENIGN"
    parts.append(bk)

    # one attack burst per family, each in its own time window (like the real data)
    sizes = {"BRUTE_FORCE": 400, "PORT_SCAN": 500, "DOS": 600, "WEB_ATTACK": 150, "BOTNET": 200}
    for i, fam in enumerate(families):
        n = sizes[fam]
        start = T0 + 0.1 * DAY_S + i * 0.17 * DAY_S
        span = {"DOS": 120.0, "PORT_SCAN": 60.0, "BOTNET": 3600.0}.get(fam, 600.0)
        t = np.sort(rng.uniform(start, start + span, n))
        if fam == "BOTNET":  # regular beacon gaps
            t = start + np.arange(n) * (span / n) + rng.normal(0, 0.5, n)
            t = np.sort(t)
        victim = INTERNAL + "25"
        dsts = [victim] * n
        srcs = [ATTACKER] * n
        if fam == "BOTNET":
            srcs, dsts = [INTERNAL + "17"] * n, ["205.174.165.69"] * n
        parts.append(_flows(rng, fam, n, t, srcs, dsts))

    df = pd.concat(parts, ignore_index=True).sort_values("ts", kind="stable").reset_index(drop=True)
    # same column order as the cleaned CICIDS frame
    cols = ["ts", "src_ip", "src_port", "dst_ip", "dst_port", "protocol"] + \
           [f for f in CANONICAL_FEATURES if f not in ("dst_port", "protocol")] + ["label"]
    return df[cols]


def write_mini(path: str = "tests/fixtures/mini/mini.csv", seed: int = 2026) -> None:
    """Regenerate the small committed copy: python -m ingestion.fixture"""
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    make_fixture_dataset(seed).to_csv(path, index=False)


if __name__ == "__main__":
    write_mini()
