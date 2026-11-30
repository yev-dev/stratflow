"""Offline tests for the Excel integration and safe JupyterLab lifecycle."""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
import pandas as pd
import pytest

from stratflow.config import ToolsSettings, DashboardSettings, load_app_config
from stratflow.services.jupyter_lab import JupyterLabManager, resolve_jupyter_root
from stratflow.excel.facade import StratFlowExcelService, validate_series
from stratflow.excel.cli import main as excel_main


def _series() -> pd.Series:
    idx = pd.bdate_range("2025-01-01", periods=160)
    data = pd.Series(np.linspace(100, 113, len(idx)), index=idx, name="vendor")
    data.iloc[40:44] = np.nan
    return data


def test_config_exposes_tools_and_dashboard(tmp_path):
    config = load_app_config()
    assert "Tools" in config.dashboard.enabled_tabs
    assert config.tools.jupyter_launch_enabled is False
    assert config.tools.jupyter_port == 0
    assert ToolsSettings(jupyter_port=8888).jupyter_port == 8888
    with pytest.raises(ValueError):
        ToolsSettings(jupyter_port=-1)
    with pytest.raises(ValueError):
        DashboardSettings(enabled_tabs=("Tools", "Tools"))
    assert resolve_jupyter_root(str(tmp_path)) == tmp_path


def test_jupyter_explicit_opt_in(tmp_path):
    m = JupyterLabManager()
    with pytest.raises(PermissionError):
        m.start(tmp_path, enabled=False)
    assert not m.status().running
    m.stop()


def test_jupyter_start_stop_mocked(tmp_path):
    """Jupyter start must be shell-free, loopback-bound and use a token."""
    m = JupyterLabManager()
    proc = MagicMock()
    proc.pid = 1234
    proc.poll.return_value = None
    proc.wait.return_value = 0
    with patch("stratflow.services.jupyter_lab.importlib.util.find_spec", return_value=object()), \
         patch("stratflow.services.jupyter_lab.subprocess.Popen", return_value=proc) as launch, \
         patch("stratflow.services.jupyter_lab.Path.home", return_value=tmp_path):
        result = m.start(tmp_path, enabled=True)
        assert result.running and result.pid == 1234
        assert result.url.startswith("http://127.0.0.1:") and "token=" in result.url
        assert "--ServerApp.ip=127.0.0.1" in launch.call_args.args[0]
        assert launch.call_args.kwargs["shell"] is False
        assert len(launch.call_args.kwargs["env"]["JUPYTER_TOKEN"]) >= 24
        m.stop()
        assert proc.terminate.called
        assert not m.status().running


def test_excel_gap_fill_preserves_originals():
    s = _series()
    service = StratFlowExcelService(load_app_config())
    result = service.gap_fill(s, method="forward_fill")
    assert result["reconstructed"].notna().all()
    assert result["reconstructed"][s.notna()].equals(s[s.notna()])
    assert int(result["imputed"].sum()) == 4


def test_excel_research_and_resample():
    s = _series().ffill()
    service = StratFlowExcelService(load_app_config())
    assert not service.research(s, methods=("forward_fill", "kalman")).empty
    weekly = service.resample(s, frequency="W-FRI", rule="last")
    assert len(weekly) < len(s)
    assert weekly.notna().any()


def test_excel_invalid_series_rejected():
    idx = pd.date_range("2025-01-01", periods=4)
    s = pd.Series([1, 2, 3, np.inf], index=idx)
    with pytest.raises(ValueError, match="Infinite"):
        validate_series(s)
    with pytest.raises(ValueError, match="unique"):
        validate_series(pd.Series([1, 2, 3], index=[idx[0], idx[0], idx[1]]))


def test_excel_cli(capsys):
    assert excel_main(["capabilities"]) == 0
    assert "construction" in capsys.readouterr().out
    assert excel_main(["demo"]) == 0
    assert '"preserves_observations": true' in capsys.readouterr().out


def test_excel_approvals_reject_blank_actor():
    service = StratFlowExcelService(load_app_config())
    with pytest.raises(ValueError, match="named reviewer"):
        service.approve_sources("not_a_run", ["vendor_1"], actor=" ")
    with pytest.raises(ValueError, match="named reviewer"):
        service.finalize("not_a_run", approve=True, actor="")


def test_excel_addin_exposes_all_macro_entry_points():
    from stratflow.excel import addin
    names = ["show_capabilities", "screen_anomalies", "fill_gaps", "research_compare",
             "evaluation_backtest", "resample_data", "market_history", "start_construction",
             "approve_sources", "attach_proxy", "propose_candidate",
             "finalize_construction", "run_agent", "inspect_run", "list_construction_runs",
             "model_drift", "evaluate_detectors", "advise_gap_method", "compare_construction"]
    assert all(callable(getattr(addin, n)) for n in names)


def test_excel_exports_template_and_macro_module(tmp_path):
    from stratflow.excel.cli import export_template
    outputs = export_template(tmp_path)
    assert {p.suffix for p in outputs} == {".xlsx", ".bas", ".md"}
    assert all(p.stat().st_size > 100 for p in outputs)
    assert b"RunPython" in (tmp_path / "StratFlowMacros.bas").read_bytes()
