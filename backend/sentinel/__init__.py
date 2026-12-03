"""Sentinel (detection) module. Owner: Person 3.

Exports are enabled as each file is implemented. Ready now (no other module needed):
    windows, rules, unionfind, incident_builder (grouping core), anomaly, thresholds
Still to come (need Person 1's contracts / Person 2's provider):
    from .detector import StreamDetector
    from .train import SentinelTrainer
    from .model import SentinelModel
"""

from .incident_builder import IncidentGrouper, StreamIncidentBuilder
from .rules import RULE_IDS, RuleEngine, RuleHit, RuleThresholds

__all__ = [
    "RULE_IDS",
    "IncidentGrouper",
    "RuleEngine",
    "RuleHit",
    "RuleThresholds",
    "StreamIncidentBuilder",
]
