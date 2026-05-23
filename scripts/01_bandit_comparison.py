"""Main bandit ablation on the synthetic env.

Day 1 plots two environments side-by-side:
- HOMOGENEOUS  (1 user type)   : classical regret demo — non-contextual bandits converge sub-linearly
- HETEROGENEOUS (4 user types) : motivation for contextual bandits — non-contextual is stuck at linear regret

Day 3 will add LinUCB to the heterogeneous panel, where it should dominate.

Outputs:
- results/bandit_comparison.png
- results/bandit_comparison.csv

No Claude API calls. Reproducible with --seed.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from nudge_bandit.bandits import Bandit, EpsilonGreedy, ThompsonSampling
from nudge_bandit.eval.regret import cumulative_regret
from nudge_bandit.reward import UserSimulator, scalar_reward

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


@dataclass
class RunResult:
    name: str
    cum_regret: np.ndarray
    achieved_total: float


def run_bandit(bandit: Bandit, sim: UserSimulator, T: int, weight: float) -> RunResult:
    oracle = np.empty(T, dtype=np.float64)
    achieved = np.empty(T, dtype=np.float64)
    for t in range(T):
        ctx = sim.sample_context()
        arm, _prop = bandit.select()
        reward = sim.step(ctx, arm)
        r = scalar_reward(reward, weight)
        bandit.update(arm, r)
        oracle[t] = sim.oracle_reward(ctx, weight)
        achieved[t] = sim.expected_reward(ctx, arm, weight)
    return RunResult(
        name=bandit.name,
        cum_regret=cumulative_regret(oracle, achieved),
        achieved_total=float(achieved.sum()),
    )


def build_bandits(n_arms: int, seed: int) -> list[Bandit]:
    return [
        EpsilonGreedy(n_arms=n_arms, epsilon=0.1, seed=seed),
        EpsilonGreedy(n_arms=n_arms, epsilon=0.01, seed=seed),
        ThompsonSampling(n_arms=n_arms, seed=seed),
    ]


def run_env(label: str, n_user_types: int, n_arms: int, T: int, weight: float, seed: int) -> list[RunResult]:
    runs: list[RunResult] = []
    for b in build_bandits(n_arms, seed):
        sim = UserSimulator(n_arms=n_arms, n_user_types=n_user_types, seed=seed)
        runs.append(run_bandit(b, sim, T, weight))
        print(f"  [{label:13s}] {b.name:25s} cum_regret={runs[-1].cum_regret[-1]:7.2f}  reward={runs[-1].achieved_total:.2f}")
    return runs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-arms", type=int, default=5)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--weight", type=float, default=1.0, help="reward weight on CTR")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)

    print("homogeneous env (1 user type)")
    homog_runs = run_env("homogeneous", 1, args.n_arms, args.steps, args.weight, args.seed)
    print("heterogeneous env (4 user types)")
    hetero_runs = run_env("heterogeneous", 4, args.n_arms, args.steps, args.weight, args.seed)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, title, runs in zip(
        axes,
        [
            "Homogeneous env (1 user type)\nclassical sub-linear regret",
            "Heterogeneous env (4 user types)\nnon-contextual stuck at linear regret",
        ],
        [homog_runs, hetero_runs],
    ):
        for r in runs:
            ax.plot(r.cum_regret, label=r.name)
        ax.set_xlabel("step")
        ax.set_title(title)
        ax.legend(loc="upper left")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("cumulative regret (expected)")
    fig.suptitle(f"Non-contextual bandits — {args.n_arms} arms, weight={args.weight}, T={args.steps}")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "bandit_comparison.png", dpi=150)

    with (RESULTS_DIR / "bandit_comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["env", "bandit", "cum_regret", "achieved_total"])
        for r in homog_runs:
            writer.writerow(["homogeneous", r.name, f"{r.cum_regret[-1]:.4f}", f"{r.achieved_total:.4f}"])
        for r in hetero_runs:
            writer.writerow(["heterogeneous", r.name, f"{r.cum_regret[-1]:.4f}", f"{r.achieved_total:.4f}"])

    print(f"\nplot   -> {RESULTS_DIR / 'bandit_comparison.png'}")
    print(f"csv    -> {RESULTS_DIR / 'bandit_comparison.csv'}")


if __name__ == "__main__":
    main()
