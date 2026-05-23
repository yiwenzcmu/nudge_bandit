"""Day 3 ablation: LinUCB vs non-contextual baselines, swept across the multi-objective weight.

For each weight w in {0.0, 0.25, 0.5, 0.75, 1.0} we score every algorithm on the
synthetic heterogeneous env (4 user types). The bandit only ever sees the scalar
reward r = w*CTR + (1-w)*retention_proxy — but we separately accumulate the
underlying achieved CTR and achieved retention (using the simulator's hidden
matrices), which gives us a (CTR, retention) point per algorithm per weight.

The plot is a CTR-vs-retention scatter with one line per algorithm tracing
through the 5 weights. The oracle line is the upper bound any policy can reach.

Outputs:
- results/pareto_sweep.png
- results/pareto_sweep.csv

No Claude API calls. Reproducible with --seed.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from nudge_bandit.bandits import Bandit, EpsilonGreedy, LinUCB, ThompsonSampling
from nudge_bandit.reward import UserSimulator, scalar_reward
from nudge_bandit.types import FEATURE_DIM

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]


def run_policy(
    bandit: Bandit,
    sim: UserSimulator,
    T: int,
    weight: float,
    contextual: bool,
) -> tuple[float, float]:
    """Run bandit for T steps, return (mean achieved CTR, mean achieved retention).

    Achieved values use the simulator's hidden matrices (the bandit only sees
    the scalar reward). This is the standard way to plot the Pareto frontier:
    we report the underlying objectives even though the policy optimized a
    scalarization.
    """
    sum_click = 0.0
    sum_ret = 0.0
    for _ in range(T):
        ctx = sim.sample_context()
        x = ctx.to_features() if contextual else None
        arm, _prop = bandit.select(context=x) if contextual else bandit.select()
        reward = sim.step(ctx, arm)
        r = scalar_reward(reward, weight)
        if contextual:
            bandit.update(arm, r, context=x)
        else:
            bandit.update(arm, r)
        ut = ctx.user_type_idx
        sum_click += float(sim.ctr_matrix[ut, arm])
        sum_ret += float(sim.retention_matrix[ut, arm])
    return sum_click / T, sum_ret / T


def run_oracle(sim: UserSimulator, T: int, weight: float) -> tuple[float, float]:
    """Mean achieved CTR/retention of the oracle that maximizes the scalar reward per context."""
    sum_click = 0.0
    sum_ret = 0.0
    for _ in range(T):
        ctx = sim.sample_context()
        ut = ctx.user_type_idx
        per_arm = weight * sim.ctr_matrix[ut] + (1.0 - weight) * sim.retention_matrix[ut]
        a_star = int(per_arm.argmax())
        sum_click += float(sim.ctr_matrix[ut, a_star])
        sum_ret += float(sim.retention_matrix[ut, a_star])
    return sum_click / T, sum_ret / T


def make_algos(n_arms: int, n_user_types: int, seed: int):
    """Return (name, fresh-bandit-fn, fresh-sim-fn, is_contextual) tuples.

    Each algorithm gets a brand new simulator seeded identically — that way the
    context stream and the realized noise are byte-identical across algorithms,
    so any difference in outcome is the policy's fault, not the rolls'.
    """
    def sim_fn() -> UserSimulator:
        return UserSimulator(n_arms=n_arms, n_user_types=n_user_types, seed=seed)

    return [
        ("EpsilonGreedy(0.1)", lambda: EpsilonGreedy(n_arms=n_arms, epsilon=0.1, seed=seed), sim_fn, False),
        ("ThompsonSampling", lambda: ThompsonSampling(n_arms=n_arms, seed=seed), sim_fn, False),
        ("LinUCB(alpha=1.0)", lambda: LinUCB(n_arms=n_arms, n_features=FEATURE_DIM, alpha=1.0), sim_fn, True),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-arms", type=int, default=5)
    parser.add_argument("--n-user-types", type=int, default=4)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)

    rows: list[tuple[str, float, float, float]] = []  # (algo, w, ctr, ret)
    algos = make_algos(args.n_arms, args.n_user_types, args.seed)
    results: dict[str, dict[str, list[float]]] = {
        name: {"ctr": [], "ret": []} for name, *_ in algos
    }
    oracle_ctr: list[float] = []
    oracle_ret: list[float] = []

    print(f"heterogeneous env (n_user_types={args.n_user_types}, n_arms={args.n_arms}, T={args.steps})")
    for w in WEIGHTS:
        print(f"  weight={w:.2f}")
        for name, bandit_fn, sim_fn, contextual in algos:
            bandit = bandit_fn()
            sim = sim_fn()
            ctr, ret = run_policy(bandit, sim, args.steps, w, contextual)
            results[name]["ctr"].append(ctr)
            results[name]["ret"].append(ret)
            rows.append((name, w, ctr, ret))
            print(f"    {name:22s} ctr={ctr:.4f}  ret={ret:.4f}  scalar={w * ctr + (1 - w) * ret:.4f}")
        sim = UserSimulator(n_arms=args.n_arms, n_user_types=args.n_user_types, seed=args.seed)
        oc, orr = run_oracle(sim, args.steps, w)
        oracle_ctr.append(oc)
        oracle_ret.append(orr)
        rows.append(("Oracle", w, oc, orr))
        print(f"    {'Oracle':22s} ctr={oc:.4f}  ret={orr:.4f}  scalar={w * oc + (1 - w) * orr:.4f}")

    fig, ax = plt.subplots(figsize=(8, 6))
    markers = {"EpsilonGreedy(0.1)": "o", "ThompsonSampling": "s", "LinUCB(alpha=1.0)": "^"}
    for name in results:
        ax.plot(
            results[name]["ctr"],
            results[name]["ret"],
            marker=markers.get(name, "o"),
            label=name,
            linewidth=1.5,
            markersize=8,
        )
        for w, x, y in zip(WEIGHTS, results[name]["ctr"], results[name]["ret"]):
            ax.annotate(f"w={w:.2f}", (x, y), textcoords="offset points", xytext=(6, 4), fontsize=7, alpha=0.7)
    ax.plot(oracle_ctr, oracle_ret, "--", color="black", linewidth=1.0, alpha=0.6, label="Oracle")

    ax.set_xlabel("achieved CTR (higher = better)")
    ax.set_ylabel("achieved retention proxy (higher = better)")
    ax.set_title(
        f"Multi-objective Pareto sweep — heterogeneous env, T={args.steps}\n"
        f"reward = w*CTR + (1-w)*retention; sweep w in {WEIGHTS}"
    )
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "pareto_sweep.png", dpi=150)

    with (RESULTS_DIR / "pareto_sweep.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["algo", "weight", "achieved_ctr", "achieved_retention"])
        for algo, w, ctr, ret in rows:
            writer.writerow([algo, f"{w:.2f}", f"{ctr:.4f}", f"{ret:.4f}"])

    print(f"\nplot -> {RESULTS_DIR / 'pareto_sweep.png'}")
    print(f"csv  -> {RESULTS_DIR / 'pareto_sweep.csv'}")


if __name__ == "__main__":
    main()
