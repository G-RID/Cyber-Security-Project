import numpy as np
from ingestion.fixture import make_fixture_dataset, CANONICAL_FEATURES, FAMILIES


def test_deterministic():
    a, b = make_fixture_dataset(7), make_fixture_dataset(7)
    assert a.equals(b)
    assert not a.equals(make_fixture_dataset(8))


def test_schema_and_values():
    df = make_fixture_dataset(2026)
    for f in CANONICAL_FEATURES:
        assert f in df.columns
        assert np.isfinite(df[f]).all()
    assert df.ts.is_monotonic_increasing
    assert set(FAMILIES) <= set(df.label.unique()) and "BENIGN" in set(df.label)
    assert (df.duration_us >= 0).all()


def test_allowlisted_benign_present():
    df = make_fixture_dataset(2026)
    assert ((df.src_ip == "192.168.10.50") & (df.label == "BENIGN")).any()
    assert ((df.src_ip == "192.168.10.60") & (df.label == "BENIGN")).any()


def test_mini_copy_matches_generator():
    import pandas as pd
    from pathlib import Path
    mini = Path(__file__).parent / "fixtures" / "mini" / "mini.csv"
    assert mini.stat().st_size < 2_000_000
    pd.testing.assert_frame_equal(pd.read_csv(mini), make_fixture_dataset(2026), check_exact=False)


def test_fixture_config_matches_fixture_addresses():
    import yaml
    from pathlib import Path
    from ingestion.fixture import SCANNER_IP, BACKUP_SRC, BACKUP_DST
    cfg = yaml.safe_load((Path(__file__).parent.parent / "config" / "fixture.yaml").read_text())
    assert cfg["detection"]["internal_cidrs"] == ["192.168.10.0/24"]
    assert SCANNER_IP in cfg["allowlists"]["scanners"]
    assert {BACKUP_SRC, BACKUP_DST} <= set(cfg["allowlists"]["backup_hosts"])


def test_fixture_df_fixture(fixture_df):
    assert len(fixture_df) > 5000
