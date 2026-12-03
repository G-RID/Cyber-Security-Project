# Sentinel (Person 3)

Detection only: rules, classifier, anomaly detector, incident builder. Imports `contracts` and
numpy / pandas / scikit-learn / LightGBM / SHAP / joblib, nothing else from the project.

## Status

| Q | File | Status |
|---|------|--------|
| Q21 | `windows.py` | Done: SlidingCounter, SlidingDistinct, SlidingSum, GroupedWindow, RunningStats; property tests against brute force |
| Q22 | `rules.py` | Done: port_scan_ports, brute_force_rate, dos_flood |
| Q23 | `rules.py` | Done: beacon_regular, exfil_volume, lateral_admin_ports, rate_zscore |
| Q24 | `train.py`, `bundle.py`, `scripts/train.py` | Waiting for contracts (TrainingData, TrainConfig, ModelRecord) and the stub registry |
| Q25 | `anomaly.py`, `thresholds.py`, `features.py` | Done: Isolation Forest + empirical-CDF score; conf_threshold tuning |
| Q26 | `model.py` | Waiting for Q24 and contracts (ExplainableModel, Event) |
| Q27 | `detector.py` | Waiting for contracts (Detection, DetectorMode, AppConfig) and Q24 |
| Q28 | `unionfind.py`, `incident_builder.py` | Done: grouping fully tested; contract Incident output switches on when contracts land |
| Q29 | tests, `scripts/bench_sentinel.py` | Rule and builder tests done; bench needs Q27 |
| Q30 | real-data training, notebook, model card | Needs Person 2's provider and Person 6's scorecard |

Run the tests from the repository root: `PYTHONPATH=backend pytest backend/sentinel/tests`
(Person 1's pyproject will set the path once Q4 lands).

## Decisions other people rely on

- **Windows** are half-open in event time: an event counts for `[ts, ts + window_s)`.
- **Rule score** is `ramp(value, threshold, 3 * threshold)`, so a rule that only just fires scores 0.0.
  beacon_regular scores `1 - cv / beacon_cv`.
- **brute_force_rate** is keyed by `(src_ip, dst_port)`: spraying port 22 over many hosts counts together.
- **dos_flood** counts flows to one `dst_ip` in 10 s, from any source.
- **beacon_regular** runs on every `(src_ip, dst_ip)` pair; CV is population std / mean of the gaps in the
  last 1800 s. Very fast, perfectly regular traffic on one pair also counts as regular.
- **exfil_volume** counts `fwd_bytes` from an internal source to an external destination during the
  300 s after their first flow in the stream. Later bursts to a known address are not counted. At the
  start of a stream every destination is new for 300 s.
- **lateral_admin_ports**: internal source to internal destinations on the admin ports, distinct hosts in 600 s.
- **rate_zscore**: flows per 60 s bucket per source; empty minutes count as 0; fires when
  z > 4 after 30 finished minutes; std is floored at 1 flow/minute.
- A RuleHit carries at most the 50 most recent event ids of its measurement.
- **Incidents** join on shared source within 120 s, or shared destination plus the same label within 120 s.
  Merges that would make an incident 1800 s or longer are refused (that is the split). An incident closes
  when its last flow is more than 120 s old or it is 1800 s old. Ids: `INC-<int(start)>-<counter>`,
  counter counts incidents closed by this builder. label_hint: most common label, ties alphabetical.

## Fixture check (Noreen's `make_fixture_dataset(2026)`, rules only)

Rules run at about 98,000 events/s. Port scan, botnet and part of brute force are caught by rules;
the fixture DoS (60 flows / 10 s) is below dos_flows_10s (200), and the allowlisted scanner
(about 12 ports / minute) is below port_scan_ports (20). WEB_ATTACK is classifier-only by design.

## Build log

- Q21, Q22, Q23, Q25, Q28: written with an AI assistant from the Q text, tests first; every algorithm
  checked against a brute-force version with Hypothesis.
