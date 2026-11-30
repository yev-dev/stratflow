"""Regenerate the four reproducible RL training methodology notebooks.

Text, algorithms and charts live in this script so figures can be refreshed
without manually editing generated notebook outputs or methodology reports.
"""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"


def notebook(name: str, sections: list[tuple[str, str]]) -> None:
    nb = nbf.v4.new_notebook()
    nb.cells = [(nbf.v4.new_markdown_cell(value) if kind == "md"
                 else nbf.v4.new_code_cell(value)) for kind, value in sections]
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python",
                                   "name": "python3"},
                   "language_info": {"name": "python"}}
    path = OUT / name
    nbf.validate(nb)
    nbf.write(nb, path)
    print(path)


BOOT = '''from pathlib import Path
import sys
root = Path.cwd()
if not (root / "src").exists():
    root = root.parent
sys.path.insert(0, str(root / "src"))
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from stratflow.config import load_app_config
from stratflow.rl import (synthetic_equity, make_episodes, FeatureBuilder,
                       GapSelectionEnvironment, train_bandit, LinUCBPolicy,
                       evaluate_policy, FEATURE_NAMES)
config = load_app_config()
sns.set_theme(style="whitegrid")
'''

notebook("17_rl_architecture_optional_detectors.ipynb", [
("md", """# 17 · RL architecture and optional anomaly detectors

## Learning objectives

1. Understand the distinction between **detecting unusual data**, **selecting a repair method**, and **calculating the replacement value**.
2. Construct the state available to a decision policy **before** a missing observation is reconstructed.
3. Compare three detector configurations: `none`, `statistical` (rolling Z-score), and `ml` (Isolation Forest). RAG can also be selected explicitly but is **not required**.
4. See exactly which data the agent is forbidden to access.

**Architecture:** observed prices → optional anomaly detector factory → state vector → contextual-bandit policy → chosen gap filler → repaired values → offline validation/reward.

Historical RAG (`rag`, `proxy_rag`) can supply features, but is never forced on the model. Numerical gap values always come from the selected deterministic filler; the LLM does not invent prices.

**Research only:** The notebooks use simulated equity prices and hidden values known to the training simulator. They do not demonstrate a production-valid market-data model."""),
("code", BOOT),
("md", """## 1 · Generate a regime-shifting series and hide an observation

This series contains a quiet early period, a more volatile later regime, and a genuine simulated market shock. Training on varied data reduces—but does not eliminate—the risk that a policy treats genuine shocks as bad ticks.

The gap starts at a selected timestamp; the **policy sees only history up to the gap**, with the missing value hidden. Only the reward evaluator can access `episode.truth`."""),
("code", '''series = synthetic_equity(850, seed=42)
episodes = make_episodes(series, per_split=12, seed=42)
case = next(x for x in episodes["train"] if x.gap_length >= 3)
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(series.index, series.to_numpy(), label="Complete synthetic series", alpha=.65)
ax.axvspan(series.index[case.start], series.index[case.end-1], alpha=.22,
           color="orange", label="Masked training interval")
ax.axvline(series.index[int(len(series)*.60)], ls="--", color="purple", label="Train/validation boundary")
ax.set(title="Historical data, hidden training gaps and chronological split", ylabel="Synthetic equity level")
ax.legend(); plt.show()
print("Gap", case.start, case.end, "| visible history length", len(case.observed),
      "| hidden truth", case.truth.round(2).to_list())'''),
("md", """## 2 · Policy state and optional detectors

The 8-dimensional state includes gap length, volatility, recent return, momentum, a local Z-score, and the optional anomaly feature. The initial `bias` feature supports an intercept. `detector_available=0` explicitly means the chosen detector was not run or had insufficient reference history.

- `none`: no anomaly detection required; the last two fields are zero.
- `statistical`: uses the *existing* `RollingZScoreDetector` with past-only windows.
- `ml`: uses the *existing* `MLWindowDetector` (Isolation Forest by default) trained only on preceding observations.
- `vector`: existing numerical window vector detector (NumPy similarity).
- `rag`: optional historical RAG detector (LangGraph / numeric retrieval; LLM explanation disabled).
- `proxy_rag`: same but index/basket input required and strictly timestamp-aligned.

These scores measure *state information*, not guaranteed anomaly probabilities. They can be redundant or misleading; compare their predictive value using a holdout ablation."""),
("code", '''methods = ("none", "statistical", "ml")
rows = []
for method in methods:
    features = FeatureBuilder(config, anomaly_method=method)
    values = features.from_episode(case)
    rows.append(dict(detector=method, **dict(zip(FEATURE_NAMES, np.round(values, 4)))))
state_table = pd.DataFrame(rows).set_index("detector")
display(state_table)
fig, ax = plt.subplots(figsize=(11, 3.7))
sns.heatmap(state_table, cmap="coolwarm", center=0, annot=True, fmt=".2f", ax=ax)
ax.set_title("Effect of optional anomaly detector on the state representation")
plt.tight_layout(); plt.show()'''),
("md", """## 3 · Action mask and auditability

In live reconstruction, allowed actions are **forward fill**, **rolling median**, and a **causal Kalman filter**. The module forbids retrospective interpolation and full-history Random Forest because they use observations unavailable at the decision time. An agent should always be allowed to leave uncertain values unresolved or request review in a future production policy.

A numerical Z-score or Isolation Forest score does *not* give the agent permission to replace a suspicious but observed market move. Existing observations are protected by the gap-filling interface. Validation must also check how construction affects volatility, VaR/ES and tail risk."""),
("code", '''env = GapSelectionEnvironment(config)
print("Causal actions:", env.actions)
for action in env.actions:
    outcome = env.evaluate(case, action)
    print(f"{action:15s} | gap MAE={100*outcome.mae:.3f}% | reward={outcome.reward:.5f}")'''),
("md", """## Operational limitations

- Synthetic gaps are created on *complete* historical data; real missingness is often not random.
- Training features are generated only from past observations. Historical values hidden to the reward are never available during inference.
- Running one detection algorithm is not proof that its score improves repair choices. Perform an ablation and compare with simple baselines.
- RAG introduces historical regime sensitivity, index maintenance, model-version dependence and latency. It is an **optional** richer feature source, not a prerequisite.
- A missing observation and an anomalous observed price are different problems. This version learns *gap-filling selection* rather than automatic bad-tick correction.""")
])

notebook("18_rl_contextual_bandit_training.ipynb", [
("md", r"""# 18 · Train a contextual-bandit RL construction policy

## Key ideas

A **contextual bandit** is a restricted RL setup: at each decision point the policy observes the current state and selects one approved repair method. The simulator computes a reward by comparing the candidate repair with a **hidden true value**. The policy updates only from the reward for the action it actually chose.

We use a transparent **LinUCB** policy. Each action has its own linear model with an uncertainty bonus:

\[a_t = \arg\max_a\{x_t^\top \hat\theta_a+\alpha\sqrt{x_t^\top A_a^{-1}x_t}\}\]

The exploration coefficient `alpha` adjusts how aggressively the policy tries uncertain actions. A separate epsilon-style random exploration rate is used **during training only**. Holdout evaluation runs without random exploration.

The reward penalises relative price error plus return distortion. It is *not* a production-ready risk/reconstruction objective; price-level error alone can reward undesired smoothing."""),
("code", BOOT),
("md", """## 1 · Chronological training, validation and test slices

The data are split into the first 60%, next 20%, and last 20%. Gap scenarios are sampled *within* each block. Episodes in the same block may overlap, so results are demonstrations; stronger production validation needs purged/embargoed time splits and independent instruments."""),
("code", '''prices = synthetic_equity(850, seed=73)
cases = make_episodes(prices, per_split=60, seed=73)
print({k:(len(v),str(v[0].observed.index[v[0].start].date()),
                     str(v[-1].observed.index[v[-1].start].date())) for k,v in cases.items()})
fig, ax = plt.subplots(figsize=(11, 3))
ax.plot(prices.index, prices.to_numpy(), label="Synthetic equity")
ax.axvspan(prices.index[0], prices.index[int(.6*len(prices))], alpha=.1, color="green", label="Training")
ax.axvspan(prices.index[int(.6*len(prices))], prices.index[int(.8*len(prices))], alpha=.1, color="orange", label="Validation")
ax.axvspan(prices.index[int(.8*len(prices))], prices.index[-1], alpha=.1, color="red", label="Test")
ax.legend(); ax.set(title="Chronological split: no learning on the test period", ylabel="Equity level")
plt.tight_layout(); plt.show()'''),
("md", """## 2 · Train using traditional statistical anomaly features

Select `statistical`, `ml`, `vector`, or `none`. Choosing `rag` or `proxy_rag` is optional (requires existing RAG stack and aligned proxy series, respectively). For a fast reproducible example we use rolling Z-score as a state feature.

**Training architecture:** 60 train decisions → on-policy rewards → frozen policy → independent validation and test results."""),
("code", '''features = FeatureBuilder(config, anomaly_method="statistical")
env = GapSelectionEnvironment(config, retrospective=False)
output = train_bandit(cases["train"], cases["validation"], cases["test"],
                      features, env, alpha=.25, exploration=.30, seed=73)
display(output.history.head())
print("Action counts:", output.policy.counts)
print("Test policy MAE %", round(output.test.mae_pct.mean(),4),
      "| forward-fill baseline", round(output.test.baseline_mae_pct.mean(),4))'''),
("md", """## 3 · Inspect training decisions and holdout performance

The *best* algorithm is not guaranteed to be RL. Report both wins and losses. If the contextual-bandit policy underperforms forward fill on test data, that is a **model validation failure** for this experiment, not evidence to conceal."""),
("code", '''fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.lineplot(data=output.history.assign(mean_reward=output.history.reward.expanding().mean()),
             x="step", y="mean_reward", ax=axes[0]); axes[0].set(title="Mean observed training reward")
compare = pd.DataFrame({"Method":["RL policy", "Forward fill"],
                        "Test MAE %":[output.test.mae_pct.mean(),
                                      output.test.baseline_mae_pct.mean()]})
sns.barplot(data=compare, x="Method", y="Test MAE %", ax=axes[1], color="steelblue")
axes[1].set(title="Never hide the baseline comparison")
plt.tight_layout(); plt.show()
display(compare)'''),
("md", """## 4 · Inspect and serialise the trained policy

Policy JSON contains method names and linear model matrices, **not a Python pickle**. It should be versioned and approved before being used in a live construction workflow. The same file can be loaded by `TimeSeriesConstructionService.run(..., gap_method='rl')`.

Offline validation can compute a reward for every candidate because original complete prices are known. The online bandit learner itself observes only the reward of its chosen action."""),
("code", '''from tempfile import TemporaryDirectory
with TemporaryDirectory() as folder:
    path = Path(folder)/"test_policy.json"
    output.policy.save(path)
    restored = LinUCBPolicy.load(path)
    state = features.from_episode(cases["test"][0])
    assert output.policy.choose(state) == restored.choose(state)
    print("Portable JSON policy reload verified; actions:", restored.actions)'''),
("md", """## When to move to sequential PPO?

A contextual bandit assumes actions do not change the future state beyond the immediate reward. When earlier repairs change subsequent risk metrics, proxy estimates and future imputation opportunities, a *stateful* MDP is more appropriate. See notebook 20 for the Gymnasium API and an optional PPO experiment. Do not infer that PPO is better until it outperforms this and conventional baselines on strict holdouts.""")
])

notebook("19_rl_validation_drift_and_ablation.ipynb", [
("md", """# 19 · RL validation, drift, reward design and detector ablation

The critical question is not whether the policy can train, but whether it reconstructs financial series **better and more safely** than the simpler alternatives under previously unseen market conditions.

Recommended controls:

- Chronological, instrument-level, and stressed-market holdouts.
- Paired baseline tests: forward fill, median, causal Kalman, supervised method selector.
- Methodology ablation: `none` vs statistical vs ML vs optional vector/RAG.
- Metrics: normalised MAE/RMSE, short-gap vs long-gap error, volatility and correlation distortion, event preservation, VaR/ES sensitivity, method-selection mix and action confidence.
- Monitor missingness mechanism, feature distribution, policy choice frequency and realised supervised reconstruction error. Drift alone does not establish loss of accuracy.

The examples below are synthetic, small and intentionally not sufficient for production validation."""),
("code", BOOT),
("md", """## 1 · Feature drift and volatility-regime change

Generate a quiet-to-volatile transition and compare empirical return distributions. A detector trained in a calm period may overreact after volatility rises. Rewards can shift even if there is no bug in the policy."""),
("code", '''prices = synthetic_equity(850, seed=137)
rets = np.log(prices).diff().dropna()
train_ret, test_ret = rets.iloc[:int(len(rets)*.6)], rets.iloc[int(len(rets)*.8):]
fig, ax = plt.subplots(figsize=(10,4))
sns.histplot(train_ret, stat="density", bins=35, color="steelblue", alpha=.5,
             label="Training returns", ax=ax)
sns.histplot(test_ret, stat="density", bins=35, color="darkorange", alpha=.5,
             label="Test returns", ax=ax)
ax.legend(); ax.set(title="Data drift: later period has a different volatility regime", xlabel="Log return")
plt.tight_layout(); plt.show()
print("Training daily stdev", round(train_ret.std(),5),
      "Test daily stdev", round(test_ret.std(),5))'''),
("md", """## 2 · Detector ablation: no anomaly input vs statistical input

We hold seed, scenario construction and policy hyperparameters constant. Differences are still noisy because a single synthetic series is not a stable estimate; repeat over multiple instruments and seeds before claiming an improvement. ML or RAG can be included by adding their names to the list, subject to runtime and service availability."""),
("code", '''cases = make_episodes(prices, per_split=35, seed=137)
env = GapSelectionEnvironment(config)
results = []
for detector in ("none", "statistical"):
    features = FeatureBuilder(config, anomaly_method=detector)
    model = train_bandit(cases["train"], cases["validation"], cases["test"],
                         features, env, seed=137)
    results.append({"Detector":detector, "Policy test MAE %":model.test.mae_pct.mean(),
                    "Forward-fill MAE %":model.test.baseline_mae_pct.mean(),
                    "Policy test reward":model.test.reward.mean()})
metrics = pd.DataFrame(results)
display(metrics)
fig, ax = plt.subplots(figsize=(9,4))
sns.barplot(data=metrics.melt(id_vars="Detector", value_vars=["Policy test MAE %", "Forward-fill MAE %"]),
            x="Detector", y="value", hue="variable", ax=ax)
ax.set(ylabel="Holdout MAE (%)", title="Ablation: optional anomaly information is not free improvement")
plt.tight_layout(); plt.show()'''),
("md", """## 3 · Check actual reconstructed windows

Even an action that minimises pointwise MAE may change the path of returns or suppress risk. Visualise specific holdout episodes and inspect whether price moves outside gaps remain unchanged."""),
("code", '''model = train_bandit(cases["train"], cases["validation"], cases["test"],
                     FeatureBuilder(config, anomaly_method="none"), env, seed=137)
case = next(x for x in cases["test"] if x.gap_length>=5)
feat = FeatureBuilder(config, anomaly_method="none")
chosen = model.policy.choose(feat.from_episode(case))
actual = env.evaluate(case, chosen)
baseline = env.evaluate(case, "forward_fill")
fig, ax = plt.subplots(figsize=(10,4))
idx = case.observed.index[case.start-10:case.end]
ax.plot(idx, prices.loc[idx], label="Hidden true prices", marker=".")
ax.plot(case.truth.index, actual.imputed, label=f"Policy: {chosen}", marker="o")
ax.plot(case.truth.index, baseline.imputed, label="Forward fill", ls="--", marker="x")
ax.set(title="A single held-out repair: inspect error AND return path", ylabel="Price")
ax.legend(); plt.tight_layout(); plt.show()'''),
("md", """## Monitoring and deployment controls

Create a versioned approval gate requiring improvement in at least one target risk-quality objective **without a breach of any hard risk constraint**. Record policy version, training and testing periods, detector configuration, action, raw inputs, and analyst override. Drift alarms should trigger investigation, not unconditional retraining. Evaluate `proxy_rag` only with trustworthy, point-in-time benchmark data; news/LLM explanations must remain separate from numerical rewards.

**Limitations:** Synthetic episodic masks can overlap and do not reproduce non-random outages, stale data or corporate actions. Add purging/embargo across folds, instrument separation, realistic missingness, tail-event penalties and independent market-data verification before production.""")
])

notebook("20_rl_gymnasium_ppo_optional.ipynb", [
("md", """# 20 · Optional Gymnasium / PPO training architecture

This notebook explains how to extend the **bandit** into a full reinforcement-learning experiment using Gymnasium and Stable-Baselines3. PPO, unlike a contextual bandit, can learn a policy for multiple sequential decisions, but only if the environment models *genuine action-dependent future states*.

`stratflow.rl.gym_env.make_gym_env()` is a small **bandit-to-Gymnasium adapter** provided as a convenient interface demonstration, **not** a validated sequential market model. A realistic sequential environment would retain the partially reconstructed series, update future features, and control both repair timing and risk penalties.

External RL packages are **optional**. Install `python -m pip install -e '.[rl]'` (Python 3.11 Conda environment). No LLM/Ollama is required for PPO training. RAG features can be enabled separately."""),
("code", BOOT),
("md", """## 1 · Standard Gymnasium transition contract

- `reset(seed, options)` → `(observation, info)`
- `step(action)` → `(next_observation, reward, terminated, truncated, info)`
- `observation_space`: numerical feature vector.
- `action_space`: discrete choice of allowed gap fillers.

The environment must **never** expose held-out true values through observations. Ground truth may be accessed only to compute simulated training rewards. This Gym wrapper cycles over independent gaps; transitions are not a financial-market simulator."""),
("code", '''prices = synthetic_equity(650, seed=101)
cases = make_episodes(prices, per_split=12, seed=101)
features = FeatureBuilder(config, anomaly_method="none")
env = GapSelectionEnvironment(config)
try:
    import gymnasium as gym
    from stratflow.rl.gym_env import make_gym_env
    rl_env = make_gym_env(cases["train"], features, env)
    x, info = rl_env.reset(seed=101)
    print("Observation shape:", x.shape, "action space:", rl_env.action_space)
    for _ in range(3):
        x, reward, terminated, truncated, info = rl_env.step(0)
        print("Demo transition", round(reward,6), info)
except ImportError:
    print("Optional Gymnasium package not installed. Install the 'rl' extra to run transitions.")'''),
("md", """## 2 · Optional PPO learning loop

If `stable_baselines3` and Gymnasium are installed, enable `RUN_PPO=True`. Use training episodes only. Report the test results separately and against all simple baselines; an apparently successful optimisation run is **not** proof of improved market-data quality.

For real sequential PPO: define a finite episode with multiple gaps in a rolling series, ensure each action updates the future state, introduce an explicit STOP/ESCALATE action, include risk constraints and track drawdowns of policy performance. Do not allow future values or retrospective-only methods in a live environment."""),
("code", '''RUN_PPO = False  # explicitly opt in; can take time and needs stratflow[rl]
if RUN_PPO:
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_checker import check_env
    from stratflow.rl.gym_env import make_gym_env
    training_env = make_gym_env(cases["train"], features, env)
    check_env(training_env, warn=True)
    ppo = PPO("MlpPolicy", training_env, verbose=0, seed=101, n_steps=64,
              batch_size=32, learning_rate=3e-4)
    ppo.learn(total_timesteps=512)
    print("PPO tutorial complete. Validate on a genuine chronological holdout.")
else:
    print("PPO disabled by default. Set RUN_PPO=True after installing RL extras.")'''),
("md", """## 3 · Recommended research sequence

1. Reproduce the contextual-bandit baseline, including false failures and policy drift.
2. Create controlled sequential gap episodes where chosen actions affect later states.
3. Define transaction/risk penalties (tail distortion, loss of genuine shocks, source-confidence errors).
4. Train PPO only against training periods; tune on validation; freeze before test.
5. Compare production runtime and model maintenance cost with a supervised method selector.

The agent must be allowed to refuse reconstruction when data integrity is uncertain. LLM-generated descriptions should be audited separately and must not influence hidden reward calculations.""")
])
