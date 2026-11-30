"""SQLite time-series CRUD, gap preservation and audit coverage."""

from sqlite3 import IntegrityError

import numpy as np
import pandas as pd
import pytest

from stratflow.config import DatabaseSettings
from stratflow.db.factory import create_db_store


@pytest.fixture
def db(tmp_path):
    store = create_db_store(DatabaseSettings(sqlite_path=str(tmp_path / "series.db")))
    yield store
    store.close()


@pytest.fixture
def sample_series():
    times = pd.bdate_range("2024-01-01", periods=5, tz="UTC")
    return pd.Series([100, 101, np.nan, 103, 104], index=times, name="FX")


def test_insert_select_update_upsert_and_audit(db, sample_series):
    assert db.insert_series("EURUSD", sample_series) == 5
    loaded = db.select_series("EURUSD")
    assert loaded.isna().sum() == 1
    assert len(loaded) == 5
    assert db.update_value("EURUSD", sample_series.index[2], 102.0)
    assert db.select_series("EURUSD").iloc[2] == 102
    assert not db.update_value("EURUSD", "1999-01-01", 99)
    updated = sample_series.iloc[3:].copy()
    updated.iloc[0] = 333
    db.upsert_series("EURUSD", updated)
    assert db.select_series("EURUSD").iloc[3] == 333
    assert len(db.select_series("EURUSD", start=sample_series.index[3])) == 2
    report_id = db.record_operation("EURUSD", "gap_fill", {"filled": 1})
    operations = db.get_operations("EURUSD")
    assert operations[0]["operation_id"] == report_id
    assert operations[0]["details"] == {"filled": 1}
    assert db.list_series()[0]["observations"] == 5


def test_duplicate_insert_is_rolled_back(db, sample_series):
    db.insert_series("bond", sample_series)
    with pytest.raises(IntegrityError):
        db.insert_series("bond", sample_series)
    assert len(db.select_series("bond")) == 5
    db.insert_series("bond", sample_series.iloc[:2], replace=True)
    assert len(db.select_series("bond")) == 2


def test_parameterized_ids_do_not_execute_sql(db, sample_series):
    malicious_id = "x'; DROP TABLE series_values;--"
    db.upsert_series(malicious_id, sample_series)
    assert len(db.select_series(malicious_id)) == 5
    assert db.list_series()[0]["series_id"] == malicious_id
