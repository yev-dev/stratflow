"""YAML configuration and document comparison tests."""

import json

import pytest

from stratflow.config import AppConfig, load_app_config
from stratflow.tools.file_compare import compare_files


def test_default_yaml_configuration():
    cfg = load_app_config()
    assert isinstance(cfg, AppConfig)
    assert cfg.database.backend == "sqlite"
    assert cfg.embedding.model.startswith("ollama/")
    assert cfg.gap_filling.method == "forward_fill"


def test_configuration_rejects_unknown_fields(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("database:\n  magic: 5\n")
    with pytest.raises(ValueError, match="Unknown keys"):
        load_app_config(path)


def test_compare_csv_reports_differences():
    left = b"date,value\n2024-01-01,1\n2024-01-02,2\n"
    right = b"date,value\n2024-01-01,1\n2024-01-02,3\n"
    report = compare_files("a.csv", left, "b.csv", right)
    assert not report.identical
    assert report.summary["added_lines"] == 1
    assert report.summary["removed_lines"] == 1
    assert "2024-01-02,3" in report.unified_diff
    assert "File comparison" in report.to_markdown()


def test_compare_json_ignores_key_order():
    a = json.dumps({"x": 1, "y": 2}).encode()
    b = json.dumps({"y": 2, "x": 1}).encode()
    assert compare_files("one.json", a, "two.json", b).identical
