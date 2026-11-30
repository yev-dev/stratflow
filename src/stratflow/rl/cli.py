"""Train a small, inspectable RL policy without Ollama, Qdrant or web access."""
import argparse
import json
from pathlib import Path

from stratflow.config import load_app_config
from stratflow.utils.paths import resolve_home_path
from .environment import GapSelectionEnvironment
from .features import ANOMALY_OPTIONS, FeatureBuilder
from .simulation import make_episodes, synthetic_equity
from .training import train_bandit


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="stratflow contextual-bandit RL training")
    parser.add_argument("--detector", choices=ANOMALY_OPTIONS, default="statistical")
    parser.add_argument("--episodes", type=int, default=50, help="Episodes per split")
    parser.add_argument("--observations", type=int, default=850)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile", choices=("dev", "uat", "prod"), default="dev")
    parser.add_argument("--output", default="data/rl_bandit_policy.json")
    parser.add_argument("--retrospective", action="store_true")
    args = parser.parse_args(argv)
    if args.detector == "proxy_rag":
        parser.error("For proxy_rag, supply aligned index prices via the Python API")
    cfg = load_app_config(profile=args.profile)
    episodes = make_episodes(synthetic_equity(args.observations, seed=args.seed),
                             per_split=args.episodes, seed=args.seed)
    features = FeatureBuilder(cfg, anomaly_method=args.detector)
    env = GapSelectionEnvironment(cfg, retrospective=args.retrospective)
    output = train_bandit(episodes["train"], episodes["validation"],
                          episodes["test"], features, env, seed=args.seed)
    path = Path(resolve_home_path(args.output))
    output.policy.save(path)
    print(json.dumps({"saved_policy": str(path), "detector": args.detector,
                      "actions": list(env.actions),
                      "validation_mean_mae_pct": round(float(output.validation.mae_pct.mean()), 5),
                      "test_mean_mae_pct": round(float(output.test.mae_pct.mean()), 5),
                      "test_forward_fill_mae_pct": round(float(output.test.baseline_mae_pct.mean()), 5)},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
