"""Generate a self-contained beginner RL tutorial notebook for stratflow.

Run: python scripts/build_rl_beginner_notebook.py
No external services or proprietary data are required.
"""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'notebooks' / '21_rl_for_time_series_beginners.ipynb'

cells = []
def md(txt):
    cells.append(nbf.v4.new_markdown_cell(txt.strip()))
def code(txt):
    cells.append(nbf.v4.new_code_cell(txt.strip()))

md(r'''
# Reinforcement learning for financial time-series construction
### A beginner's practical tutorial — **no Ollama, no RAG, no RL framework required**

**Goal:** Teach a small agent to choose *how* to fill missing equity prices, using three existing methods. It does **not** directly invent financial prices. We first train on simulated data where the original observations are known, then evaluate on new, unseen examples.

**What you'll learn:**
1. Why fixed gap-filling rules sometimes fail.
2. What an **agent**, **state**, **action**, **reward**, **exploration** and **policy** mean.
3. How to train a **contextual multi-armed bandit** (the simplest useful RL-style selector).
4. How to test it against fixed baselines without leaking future information.
5. Where *statistical*, *ML*, and optional *RAG* anomaly detectors belong.

> **Scope:** Educational synthetic prices, not a trading model or approved market-data repair. This notebook demonstrates a small **tabular contextual bandit**. The main `stratflow` package implements a more advanced **LinUCB** contextual bandit with reusable detectors, action constraints and training services. Full sequential RL/PPO is a later extension.

**How to run:** Run All in JupyterLab. Only `numpy`, `pandas` and `matplotlib` are required; `scikit-learn` is optional for a bonus detector cell. All random data is reproducible.
''')

md(r'''
## 1. Imagine an equity price with missing observations

The red dashed portion represents missing data. We need to decide which *approved* reconstruction method to use.

We will compare:

- **Forward fill** — assume the last known price remains unchanged.
- **Trend extrapolation** — continue the recent historical return trend.
- **Index proxy** — use observed index returns and the equity's *past* estimated sensitivity (beta).

All three methods are **causal** in this experiment: they use information available **before or during the gap**, never the future equity price. During training we keep the true masked prices separately, solely to calculate the reward.
''')
code(r'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict

SEED = 2026
rng = np.random.default_rng(SEED)
plt.rcParams.update({'figure.figsize': (10, 4.2), 'axes.grid': True, 'grid.alpha': 0.2})

# A simple example: 10 known equity prices followed by a 4-day missing section.
known = np.array([99.7, 100.0, 100.3, 100.7, 101.0, 101.4, 101.6, 102.1, 102.3, 102.5])
missing_truth = np.array([103.0, 103.7, 104.2, 104.9])
x = np.arange(len(known) + len(missing_truth))
observed = np.r_[known, np.full(len(missing_truth), np.nan)]
plt.plot(x, np.r_[known, missing_truth], '--', alpha=0.65, label='True price (hidden during repair)')
plt.plot(x, observed, 'o-', label='Available equity observations')
plt.axvspan(len(known)-0.5, x[-1]+0.5, alpha=0.09, color='orange', label='Missing interval')
plt.title('An equity time series with a missing interval')
plt.xlabel('Trading day'); plt.ylabel('Price'); plt.legend(); plt.show()
''')

md(r'''
## 2. State → action → reward → learning

| Term | Meaning in plain English | Example |
|---|---|---|
| **State** | What we know when the gap begins | Index correlation: high; gap: long |
| **Action** | One methodology we choose | Proxy-based fill |
| **Reward** | How well it worked on historical, deliberately hidden values | Negative reconstruction error |
| **Policy** | The agent's learned decision rule | In high-correlation regimes, favour proxy |
| **Exploration** | Trying other approved actions to discover better ones | Occasionally choose trend over proxy |

At a training step:

```text
Past prices + proxy evidence
           ↓
   Determine observable STATE
           ↓
   Choose a gap-filling ACTION
           ↓
   Compare with withheld true values  ← training only
           ↓
   Calculate REWARD and update action preference
```

**Crucial:** A historical true price may be used to *evaluate* an action during training, but it must **never be part of the state or input used to choose the action**. At inference, the truth is not available.
''')

md(r'''
## 3. Create three kinds of historical situations

We generate synthetic price histories representing:

- **Quiet/noisy equity:** little systematic trend and weak index relationship.
- **Trending equity:** a fairly steady daily trend, not well explained by the index.
- **Index-linked equity:** a relatively stable beta relationship to an index.

Each training example has 60 prior trading-day observations and a missing interval of 1–5 days. The agent sees the *prior history* and the index values available through the gap; only the training simulator sees the true equity prices inside the gap.

This is a controlled demonstration. In real data, regimes overlap, beta is unstable, liquidity differs, and missingness is often not random.
''')
code(r'''
ACTIONS = ('forward_fill', 'trend', 'index_proxy')

def make_case(seed, *, regime=None, length=None, volatility_scale=1.0):
    r = np.random.default_rng(int(seed))
    regime = regime or r.choice(['quiet', 'trend', 'index_linked'])
    n_pre = 60
    gap = int(length or r.integers(1, 6))
    market_returns = r.normal(0.0002, 0.010 * volatility_scale, n_pre + gap)
    if regime == 'quiet':
        eq_returns = r.normal(0.0, 0.0018 * volatility_scale, n_pre + gap)
    elif regime == 'trend':
        # Persistently trending prices: extrapolation can outperform a flat hold.
        direction = r.choice([-1.0, 1.0])
        eq_returns = direction * 0.0040 + r.normal(0.0, 0.0007 * volatility_scale, n_pre + gap)
    elif regime == 'index_linked':
        eq_returns = 1.2 * market_returns + r.normal(0.0, 0.0009 * volatility_scale, n_pre + gap)
    else:
        raise ValueError(regime)
    equity = 100 * np.r_[1., np.cumprod(1 + eq_returns)]
    index = 100 * np.r_[1., np.cumprod(1 + market_returns)]
    start = n_pre + 1  # last known equity index = n_pre
    # The two histories are always aligned. The missing equity truth is held separately.
    return {'equity': equity, 'index': index, 'start': start, 'gap': gap,
            'regime_for_evaluation_only': regime}

example = make_case(501, regime='index_linked', length=4)
print('Known observations:', example['start'], '| Hidden observations:', example['gap'])
''')

md(r'''
## 4. Define the approved gap-filling actions

These are ordinary deterministic Python algorithms; **RL does not replace them**.

- `forward_fill`: constant last observed price.
- `trend`: average the last 8 *past* daily returns and project that trend forward (with a safety clamp).
- `index_proxy`: estimate beta using *past equity and index returns*, then apply observed index returns in the gap.

Proxy estimates may be unsuitable if the index relationship is unstable. For simplicity, beta is fitted once from the preceding 40 daily returns, not continuously refitted through the gap.
''')
code(r'''
def reconstruct(case, action):
    p = case['equity']; idx = case['index']
    t = case['start']; gap = case['gap']; last = p[t - 1]
    if action == 'forward_fill':
        return np.full(gap, last)
    if action == 'trend':
        hist_ret = np.diff(p[:t]) / p[:t-1]
        daily = float(np.clip(hist_ret[-8:].mean(), -0.02, 0.02))
        return last * (1 + daily) ** np.arange(1, gap + 1)
    if action == 'index_proxy':
        eq_ret = np.diff(p[:t]) / p[:t-1]
        ind_ret = np.diff(idx[:t]) / idx[:t-1]
        past_ind, past_eq = ind_ret[-40:], eq_ret[-40:]
        beta = float(np.cov(past_ind, past_eq, ddof=0)[0, 1] /
                     max(np.var(past_ind), 1e-12))
        beta = float(np.clip(beta, -3., 3.))
        future_index_ret = idx[t:t+gap] / idx[t-1:t+gap-1] - 1
        return last * np.cumprod(1 + beta * future_index_ret)
    raise ValueError(action)

truth = example['equity'][example['start']:example['start'] + example['gap']]
predictions = {a: reconstruct(example, a) for a in ACTIONS}
fig, ax = plt.subplots()
prior = np.arange(example['start'] - 12, example['start'])
ax.plot(prior, example['equity'][prior], 'ko-', label='Known equity history')
target_idx = np.arange(example['start'], example['start'] + example['gap'])
ax.plot(target_idx, truth, 'ko--', alpha=0.75, label='Hidden truth (evaluation only)')
for name, values in predictions.items():
    ax.plot(target_idx, values, 'o--', label=name)
ax.axvspan(target_idx[0]-.4, target_idx[-1]+.4, color='orange', alpha=.09)
ax.set(title='One gap, three possible repairs', xlabel='Trading day', ylabel='Equity price')
ax.legend(ncol=2); plt.show()

print(pd.DataFrame({
    'method': list(ACTIONS),
    'MAE': [np.mean(abs(predictions[a] - truth)) for a in ACTIONS]
}).round(4).to_string(index=False))
''')

md(r'''
## 5. Build a simple, *observable* state

Instead of a complex feature vector, we assign each gap to an easy-to-understand context:

1. Does the equity have a **strong relationship to the index**? Use the correlation estimated from historical returns.
2. Is the equity **trending**? Use its average recent return, relative to observed return variation.
3. Is the gap **short (1–2)** or **long (3–5)**?

**Regime names used when generating simulations are hidden from the policy.** It only receives features it could really observe before repairing a gap. We show the true regime later solely to explain validation results.
''')
code(r'''
def observable_state(case):
    p, idx, t = case['equity'], case['index'], case['start']
    re = np.diff(p[:t]) / p[:t-1]
    rm = np.diff(idx[:t]) / idx[:t-1]
    corr = float(np.corrcoef(re[-40:], rm[-40:])[0, 1])
    drift = float(re[-30:].mean())
    dispersion = float(re[-30:].std())
    if corr > 0.75:
        regime_hint = 'index-linked'
    elif abs(drift) > 0.0017 and abs(drift) > 0.9 * dispersion:
        regime_hint = 'trending'
    else:
        regime_hint = 'quiet/other'
    length_hint = 'short' if case['gap'] <= 2 else 'long'
    return f'{regime_hint} | {length_hint}'

for regime in ['quiet', 'trend', 'index_linked']:
    case = make_case(120, regime=regime, length=3)
    print(f'Generated for {regime:12} → policy observes: {observable_state(case)}')
''')

md(r'''
## 6. Define the reward

During training, we deliberately mask known prices. This lets us compare our reconstructed prices with the *held-out* originals.

We use one simple reward:

\[
\text{Reward} = -100 \times \frac{\operatorname{mean}(|\text{reconstructed} - \text{true}|)}{\text{last known price}}
\]

In plain English: **less reconstruction error → a reward closer to zero → better**. A reward of −0.1 is better than −2.0.

Real construction policies need additional penalties for risk distortion, invalid constraints, altered tail events and excessive uncertainty. We deliberately omit those to teach the core RL loop first.
''')
code(r'''
def reward_for(case, action):
    t, g = case['start'], case['gap']
    truth = case['equity'][t:t+g]
    pred = reconstruct(case, action)
    return -100 * float(np.mean(np.abs(pred - truth)) / case['equity'][t-1])

print(pd.DataFrame({
    'method': ACTIONS,
    'reward (higher is better)': [round(reward_for(example, a), 5) for a in ACTIONS]
}).to_string(index=False))
''')

md(r'''
## 7. Train a contextual bandit (our first RL policy)

The agent keeps a table of average observed rewards for each **state + action** combination.

**Epsilon-greedy exploration:**
- With probability `epsilon`, try a randomly selected approved action.
- Otherwise choose the action with the highest average reward observed in this state.
- After seeing the reward in training, update **only the chosen action's estimate**.

The `Q` table is not a neural network. That's deliberate—you can inspect every decision.

**Note:** This is a contextual bandit, not multi-step Q-learning. There are no long-horizon state transitions or discounted future rewards in this notebook.
''')
code(r'''
train_cases = [make_case(10_000 + i) for i in range(900)]
test_cases = [make_case(100_000 + i) for i in range(240)]

class SimpleContextualBandit:
    def __init__(self, actions, epsilon=0.25, seed=23):
        self.actions = list(actions)
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.counts = defaultdict(int)
        self.q = defaultdict(float)  # running mean reward for state/action

    def choose(self, state, training=False):
        if training and self.rng.random() < self.epsilon:
            return str(self.rng.choice(self.actions))
        # Explore an untried action in training, before exploiting best estimate.
        if training:
            untried = [a for a in self.actions if self.counts[(state, a)] == 0]
            if untried:
                return str(self.rng.choice(untried))
        return max(self.actions, key=lambda a: self.q[(state, a)])

    def update(self, state, action, reward):
        key = (state, action)
        self.counts[key] += 1
        n = self.counts[key]
        self.q[key] += (reward - self.q[key]) / n

agent = SimpleContextualBandit(ACTIONS)
training_log = []
for step, case in enumerate(train_cases):
    state = observable_state(case)
    action = agent.choose(state, training=True)
    reward = reward_for(case, action)
    agent.update(state, action, reward)
    training_log.append({'step': step+1, 'state': state, 'action': action, 'reward': reward})
training_log = pd.DataFrame(training_log)
print('Training examples:', len(training_log))
print('Chosen actions during training:')
print(training_log.action.value_counts().to_string())
''')

md(r'''
## 8. Watch what the agent learned

The first chart shows the recent average training reward (higher is better). Exploration means it will **not** rise smoothly, and an improving curve is not proof of better performance on unseen data.

The second chart is the learned decision table. Each row is an observable state and each column is a reconstruction action; the best learned action is marked with an asterisk.
''')
code(r'''
training_log['rolling_reward'] = training_log['reward'].rolling(65, min_periods=10).mean()
fig, ax = plt.subplots()
ax.plot(training_log.step, training_log.rolling_reward)
ax.set(title='Training: rolling average reward (higher is better)', xlabel='Training example', ylabel='Reward (negative % error)')
plt.show()

states = sorted({observable_state(c) for c in train_cases})
rows = []
for state in states:
    values = {a: agent.q[(state, a)] for a in ACTIONS}
    best = max(values, key=values.get)
    rows.append({'observed state': state, 'preferred action': best,
                 **{f'{a} reward': round(v, 3) for a, v in values.items()}})
learned = pd.DataFrame(rows)
display(learned)

fig, ax = plt.subplots(figsize=(9.5, 4.5))
heat = np.array([[agent.q[(s, a)] for a in ACTIONS] for s in states])
plot = ax.imshow(heat, cmap='viridis', aspect='auto')
ax.set_xticks(np.arange(len(ACTIONS)), ACTIONS, rotation=15)
ax.set_yticks(np.arange(len(states)), states)
ax.set_title('Learned average reward per state/action (brighter is better)')
for i in range(len(states)):
    best = int(np.argmax(heat[i]))
    for j in range(len(ACTIONS)):
        ax.text(j, i, f'{heat[i,j]:.2f}' + (' ★' if j == best else ''),
                ha='center', va='center', fontsize=9,
                color=('white' if heat[i,j] < np.nanmedian(heat) else 'black'))
fig.colorbar(plot, ax=ax, label='Reward'); plt.tight_layout(); plt.show()
''')

md(r'''
## 9. Test on **new** gaps — no learning or exploration

The policy is frozen on the held-out set. We compare against each fixed method, and report error **by underlying generated scenario**, which the policy itself was never told.

This is the test that matters. Sometimes a trained policy loses to a simple baseline; if that happens, the correct conclusion is that the policy isn't ready, not that the reward needs to be hidden.
''')
code(r'''
def evaluate(cases, choice):
    rows = []
    for case in cases:
        a = choice(case)
        rows.append({'regime (evaluation only)': case['regime_for_evaluation_only'],
                     'gap': case['gap'], 'action': a, 'MAE (% of last price)': -reward_for(case, a)})
    return pd.DataFrame(rows)

pol_results = evaluate(test_cases, lambda c: agent.choose(observable_state(c)))
fixed_results = {a: evaluate(test_cases, lambda c, a=a: a) for a in ACTIONS}
summary = pd.DataFrame({'method': ['Learned bandit'] + list(ACTIONS),
                        'held-out MAE %': [pol_results['MAE (% of last price)'].mean()]
                        + [fixed_results[a]['MAE (% of last price)'].mean() for a in ACTIONS]})
display(summary.sort_values('held-out MAE %').round(4))
fig, ax = plt.subplots()
plot_data = summary.sort_values('held-out MAE %')
ax.barh(plot_data['method'], plot_data['held-out MAE %'])
ax.invert_yaxis()
ax.set(xlabel='Average absolute reconstruction error (% of last known price)',
       title='Held-out performance: trained policy vs fixed approaches')
plt.show()

scenario_rows = []
for reg in ['quiet', 'trend', 'index_linked']:
    scenario_rows.append({'regime': reg, 'bandit': pol_results.loc[pol_results['regime (evaluation only)']==reg,
                                                                     'MAE (% of last price)'].mean(),
                          **{a: fixed_results[a].loc[fixed_results[a]['regime (evaluation only)']==reg,
                                                     'MAE (% of last price)'].mean() for a in ACTIONS}})
scenario_df = pd.DataFrame(scenario_rows).set_index('regime')
display(scenario_df.round(4))
scenario_df.plot(kind='bar', rot=0, figsize=(10,4.3))
plt.title('Which strategy works in which market regime?')
plt.ylabel('Held-out MAE (%): lower is better'); plt.tight_layout(); plt.show()
''')

md(r'''
## 10. Make a decision you can explain

Pick an example. The agent reports **what it observed**, **what it chose** and **how well that choice reconstructed the deliberately hidden prices**. In live operation, the final accuracy is unknown until an independently verified price is available.
''')
code(r'''
case = make_case(20261, regime='index_linked', length=4)
state = observable_state(case)
selected = agent.choose(state)
print('OBSERVABLE STATE:', state)
print('CHOSEN ACTION:  ', selected)
print('LEARNED VALUES: ', {a: round(agent.q[(state, a)], 4) for a in ACTIONS})
print('ACTUAL REWARD (ONLY IN BACKTEST):', round(reward_for(case, selected), 4))

ix = np.arange(case['start'] - 12, case['start'] + case['gap'])
plt.plot(ix[:12], case['equity'][ix[:12]], 'ko-', label='Known equity')
plt.plot(ix[12:], case['equity'][ix[12:]], 'ko--', label='Hidden truth (evaluation only)')
for a in ACTIONS:
    plt.plot(ix[12:], reconstruct(case, a), 'o--', lw=2 if a==selected else 1,
             alpha=1.0 if a==selected else .55, label=f'{a}' + (' ← policy' if a==selected else ''))
plt.axvspan(ix[12] - .5, ix[-1] + .5, alpha=.08, color='orange')
plt.title('The learned agent selects from three *existing* methods')
plt.xlabel('Trading day'); plt.ylabel('Price'); plt.legend(ncol=2); plt.show()
''')

md(r'''
## 11. Where does anomaly detection fit? (RAG is **optional**)

The construction state can include anomaly evidence from an interchangeable detector. For example:

- **None:** no anomaly feature, the simplest baseline.
- **Statistical:** a rolling Z-score or robust median/MAD score from known historical observations.
- **ML:** Isolation Forest or another model trained on earlier observations.
- **Vector similarity:** nearest-neighbour comparison of numeric historical windows.
- **RAG (optional):** retrieve historical analogues and their numeric novelty scores, possibly with an LLM explanation. This requires additional infrastructure only when enabled.

**The detector provides an input feature; it does not replace the RL policy or decide the repaired price.** The trained policy may learn that an extreme anomaly score suggests `leave_missing` or `manual_review`—both should be added as restricted production actions even though we kept just three repair actions in this basic tutorial.

Below we calculate a **simple rolling statistical signal** on observations from *before* the gap, and (if installed) an **Isolation Forest** score. This demonstration does not need a vector database or an LLM.
''')
code(r'''
case = make_case(730, regime='index_linked', length=3)
t = case['start']
returns = pd.Series(case['equity'][:t]).pct_change().dropna()
rolling_mean = returns.rolling(20).mean().shift(1)
rolling_std = returns.rolling(20).std().shift(1)
z = ((returns - rolling_mean) / rolling_std.clip(lower=1e-8)).dropna()
print('Statistical detector: last known return Z-score =', round(float(z.iloc[-1]), 3))

try:
    from sklearn.ensemble import IsolationForest
    observed_train = returns.iloc[:-10].to_numpy().reshape(-1,1)
    recent = returns.iloc[-10:].to_numpy().reshape(-1,1)
    model = IsolationForest(n_estimators=80, contamination=0.05, random_state=13)
    model.fit(observed_train)
    ml_scores = -model.decision_function(recent)  # larger = more anomalous
    print('Optional ML detector: last anomaly score =', round(float(ml_scores[-1]), 3))
except ImportError:
    print('scikit-learn unavailable: ML example skipped. RL tutorial still works.')

z.tail(30).plot(marker='.', title='Past-only rolling Z-score: optional state signal', figsize=(9,3.3))
plt.axhline(3, ls='--', color='tomato', label='+3 threshold')
plt.axhline(-3, ls='--', color='tomato', label='-3 threshold')
plt.xlabel('Historical return index'); plt.ylabel('Z-score'); plt.legend(); plt.show()
''')

md(r'''
## 12. How could RAG be added later?

**Only if you choose to enable it**, a RAG-style anomaly service could: (1) convert past 10-day returns into numeric windows; (2) retrieve similar earlier windows; (3) calculate a calibrated novelty score; and (4) provide that score to the policy as a state feature. The retrieval must exclude current/future target observations and near-duplicate overlapping windows.

```text
Incoming known history ─→ statistical or ML anomaly score ─┐
                     └─→ optional RAG / proxy-RAG score ────┤
Known market context + gap length + index relationship ─────┤
                                                             ▼
                                                      RL decision policy
                                                             ▼
                                           Forward fill / Trend / Proxy / Review
```

RAG **retrieves evidence**; an LLM may explain the evidence, but does not need to assign scores. It is not guaranteed to improve accuracy and should be tested via a *detector ablation* (compare the same policy with and without RAG input) on held-out market regimes.
''')

md(r'''
### Bonus experiment: what happens when the proxy relationship **breaks**?

A realistic failure mode: a stock was historically correlated with an index, but a **company-specific event** causes its returns to decouple during the missing interval. The policy cannot observe the missing equity returns, so its old proxy assumption may become unsafe.

We simulate this by making the equity return inside the gap independent of the observed index. This changes only the hidden evaluation truth, not the features available to the agent. The resulting comparison shows why production policies need drift monitoring, hard constraints and an option to refuse reconstruction.

''')
code(r'''
r = np.random.default_rng(99)
broken_cases = []
for i in range(120):
    c = make_case(300_000+i, regime='index_linked', length=int(r.integers(3,6)))
    t, g = c['start'], c['gap']
    # Equity experiences a new, *unobserved* stock-specific process during the gap.
    c['equity'][t:t+g] = c['equity'][t-1] * np.cumprod(1 + r.normal(0, .002, g))
    broken_cases.append(c)

drift_comparison = pd.DataFrame({
    'method': ['Learned policy'] + list(ACTIONS),
    'MAE % after proxy break': [
        evaluate(broken_cases, lambda c: agent.choose(observable_state(c)))['MAE (% of last price)'].mean()
    ] + [evaluate(broken_cases, lambda c, a=a: a)['MAE (% of last price)'].mean() for a in ACTIONS],
})
display(drift_comparison.round(4))
plt.barh(drift_comparison['method'], drift_comparison['MAE % after proxy break'])
plt.title('Drift stress test: the historical equity-index relationship breaks')
plt.xlabel('Held-out reconstruction error (%): lower is better')
plt.gca().invert_yaxis(); plt.show()
print('Monitoring lesson: a policy that looked strong in training may degrade after a proxy regime break.')
''')

md(r'''
## 13. Validate before using it on real data

This notebook uses randomly generated independent cases. Real financial data require stricter testing:

1. **Chronological splits:** train on earlier dates, validate on intermediate dates, test on untouched later dates.
2. **No look-ahead:** never use future equity prices, future proxy constituents, later revisions or future news to make a historical decision.
3. **Compare baselines:** always evaluate forward fill, proxy fill and other fixed methods. A learned selector may be worse.
4. **Different kinds of gaps:** short/long, non-random missingness, outages during crises, thinly traded instruments, stale markets.
5. **Risk preservation:** monitor how reconstruction changes volatility, correlations, VaR, expected shortfall and genuine jumps.
6. **Data drift:** retraining may be required when the distribution of volatility, index beta, liquidity or gap frequency changes.
7. **Safe refusal:** production policies need `leave_missing` and `manual_review` actions with hard limits.

**Suggested practice:** Change `epsilon` from 0.25 to 0.05 and rerun training; then increase `volatility_scale` in held-out scenarios. Does the policy still beat a fixed baseline? What does the learned reward table reveal?
''')

md(r'''
## 14. How this connects to your actual `stratflow` project

This notebook teaches a **tabular contextual bandit** so every line is easy to inspect. The real `stratflow` RL implementation provides a **LinUCB** contextual bandit, training/evaluation services, a policy format and swappable anomaly features:

```python
# Run in a fully installed stratflow project; shown for reference only.
from stratflow.rl.policy import LinUCBPolicy
from stratflow.rl.features import FeatureBuilder
from stratflow.rl.training import train_bandit
from stratflow.rl.environment import GapSelectionEnvironment

# FeatureBuilder(..., anomaly_method="statistical")  # default, no RAG
# FeatureBuilder(..., anomaly_method="ml")           # optional ML
# FeatureBuilder(..., anomaly_method="rag")          # opt-in historical RAG
```

Related research notebooks:

| Notebook | Focus |
|---|---|
| `17_rl_architecture_optional_detectors.ipynb` | Complete training architecture |
| `18_rl_contextual_bandit_training.ipynb` | LinUCB policy training |
| `19_rl_validation_drift_and_ablation.ipynb` | Drift, holdout and baseline validation |
| `20_rl_gymnasium_ppo_optional.ipynb` | Future sequential RL/PPO |

**Takeaway:** Start with a fixed method, then a contextual bandit, then only introduce complex sequential RL if it wins on robust, unseen financial-market validation. **RAG stays optional.**
''')

nb = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'display_name':'Python 3 (ipykernel)', 'language':'python', 'name':'python3'},
    'language_info': {'name':'python','version':'3.11'},
    'stratflow': {'tutorial':'beginner-contextual-bandit','synthetic_data': True,
               'requires_ollama':False,'requires_rag':False},
})
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.validate(nb)
nbf.write(nb, OUT)
print(f'Generated {OUT} ({len(cells)} cells)')

if __name__ == '__main__':
    pass
