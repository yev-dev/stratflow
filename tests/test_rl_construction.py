"""Offline validation: statistical/ML/RL work even without Ollama or RAG."""
from pathlib import Path

import numpy as np
import pytest
import pandas as pd
import nbformat

from stratflow.config import load_app_config
from stratflow.rl import (ANOMALY_OPTIONS, CAUSAL_ACTIONS, FEATURE_NAMES,
                       FeatureBuilder, GapSelectionEnvironment, LinUCBPolicy,
                       construct_with_policy, make_episodes, synthetic_equity,
                       train_bandit)


@pytest.fixture
def setup_rl(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path / "home"))
    cfg = load_app_config()
    prices = synthetic_equity(470, seed=22)
    return cfg, prices, make_episodes(prices, per_split=6, seed=25)


def test_make_episodes_are_chronologically_separated(setup_rl):
    _, prices, cases = setup_rl
    assert len(cases["train"]) == len(cases["validation"]) == len(cases["test"]) == 6
    for split, data in cases.items():
        for case in data:
            assert case.split == split
            assert case.observed.index[-1] == prices.index[case.end - 1]
            assert case.observed.iloc[case.start:case.end].isna().all()
            assert case.truth.equals(prices.iloc[case.start:case.end])
            assert len(case.observed) == case.end
    assert max(c.start for c in cases["train"]) < min(c.start for c in cases["validation"])
    assert max(c.start for c in cases["validation"]) < min(c.start for c in cases["test"])


@pytest.mark.parametrize("method", ["none", "statistical", "ml"])
def test_anomaly_feature_is_optional(method, setup_rl):
    cfg, _, cases = setup_rl
    features = FeatureBuilder(cfg, anomaly_method=method)
    x = features.from_episode(cases["train"][-1])
    assert x.shape == (len(FEATURE_NAMES),)
    assert np.isfinite(x).all()
    if method == "none":
        assert x[-2] == x[-1] == 0
    else:
        assert x[-1] == 1


def test_invalid_or_missing_proxy_detector_configuration(setup_rl):
    cfg, _, _ = setup_rl
    with pytest.raises(ValueError, match="Unknown"):
        FeatureBuilder(cfg, anomaly_method="llm_only")
    with pytest.raises(ValueError, match="aligned historical proxies"):
        FeatureBuilder(cfg, anomaly_method="proxy_rag")


def test_contextual_bandit_fits_evaluates_saves_and_reloads(setup_rl, tmp_path):
    cfg, _, cases = setup_rl
    features = FeatureBuilder(cfg, anomaly_method="none")
    env = GapSelectionEnvironment(cfg)
    result = train_bandit(cases["train"], cases["validation"], cases["test"],
                          features, env, seed=25)
    assert sum(result.policy.counts.values()) == len(cases["train"])
    assert len(result.test) == len(cases["test"])
    assert result.test["mae_pct"].notna().all()
    path = tmp_path / "policy.json"
    result.policy.save(path)
    new = LinUCBPolicy.load(path)
    assert new.counts == result.policy.counts
    state = features.from_episode(cases["test"][0])
    assert new.choose(state) == result.policy.choose(state)


def test_action_mask_blocks_retrospective_methods(setup_rl):
    cfg, _, cases = setup_rl
    env = GapSelectionEnvironment(cfg)
    assert env.actions == CAUSAL_ACTIONS
    with pytest.raises(ValueError, match="not allowed"):
        env.evaluate(cases["train"][0], "linear")
    retrospective = GapSelectionEnvironment(cfg, retrospective=True)
    assert "linear" in retrospective.actions


def test_construct_with_policy_does_not_change_observed_data(setup_rl):
    cfg, prices, _ = setup_rl
    source = prices.copy()
    source.iloc[350:354] = np.nan
    source.iloc[401] = np.nan
    policy = LinUCBPolicy(CAUSAL_ACTIONS, len(FEATURE_NAMES))
    repaired = construct_with_policy(source, policy,
                                     FeatureBuilder(cfg, anomaly_method="none"),
                                     GapSelectionEnvironment(cfg))
    assert repaired.series.notna().all()
    assert len(repaired.decisions) == 2
    assert np.array_equal(repaired.series.loc[source.notna()].to_numpy(),
                          source.dropna().to_numpy())


def test_policy_rejects_invalid_state_or_unknown_action(setup_rl):
    policy = LinUCBPolicy(CAUSAL_ACTIONS, len(FEATURE_NAMES))
    with pytest.raises(ValueError):
        policy.choose(np.array([np.nan] * len(FEATURE_NAMES)))
    with pytest.raises(ValueError):
        policy.update(np.ones(len(FEATURE_NAMES)), "wrong", -.1)


def test_policy_does_not_erase_true_market_shocks(setup_rl):
    cfg, prices, _ = setup_rl
    policy = LinUCBPolicy(CAUSAL_ACTIONS, len(FEATURE_NAMES))
    with_gaps = prices.copy()
    with_gaps.iloc[350:352] = np.nan
    repaired = construct_with_policy(with_gaps, policy,
                                     FeatureBuilder(cfg, anomaly_method="none"),
                                     GapSelectionEnvironment(cfg)).series
    idx = with_gaps.notna()
    pd.testing.assert_series_equal(repaired.loc[idx], prices.loc[idx])


def test_rl_notebooks_exist_and_have_training_and_validation_code():
    root = Path(__file__).resolve().parents[1]
    for number, term in [(17, "statistical"), (18, "train_bandit"),
                         (19, "ablation"), (20, "PPO")]:
        files = list((root / "notebooks").glob(f"{number}_rl_*.ipynb"))
        assert len(files) == 1
        notebook = nbformat.read(files[0], as_version=4)
        nbformat.validate(notebook)
        assert term.lower() in " ".join(c.source for c in notebook.cells).lower()
        assert len(notebook.cells) >= 7
