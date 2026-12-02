"""Shared pytest fixtures for every module's CI tests (Q17).

fixture_df      pandas DataFrame, cleaned-CICIDS shape (works now)
fixture_events  list[Event] built from fixture_df (needs Q13 df_to_events + contracts)
fixture_splits  SplitFrames built from fixture_df (needs Q14 build_splits)
"""
import os
from pathlib import Path

import pytest

from ingestion.fixture import make_fixture_dataset

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("NIGHTWATCH_CONFIG", str(ROOT / "config" / "fixture.yaml"))


@pytest.fixture(scope="session")
def fixture_df():
    return make_fixture_dataset(seed=2026)


@pytest.fixture(scope="session")
def fixture_events(fixture_df):
    try:
        from contracts import DataSource
        from ingestion.feature_map import df_to_events
    except ImportError as e:  # contracts (Person 1) or Q13 not merged yet
        pytest.skip(f"fixture_events needs contracts and Q13: {e}")
    return df_to_events(fixture_df, source=DataSource.FIXTURE)


@pytest.fixture(scope="session")
def fixture_splits(fixture_df):
    try:
        from ingestion.splits import build_splits
        from contracts.config import load_config
    except ImportError as e:  # Q14 or config loader not merged yet
        pytest.skip(f"fixture_splits needs Q14 and the config loader: {e}")
    return build_splits(fixture_df, load_config())
