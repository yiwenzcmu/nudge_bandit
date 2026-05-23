"""Day 4 ablation: IPS / SNIPS / DR offline-policy-eval accuracy on the synthetic env.

For each of N seeds we:
1. Run an EpsilonGreedy(eps=0.3) behavior policy for T steps, logging propensities.
2. Define the target policy as the per-user-type oracle (deterministic argmax).
3. Compute IPS, SNIPS, DR estimates of V(target) from the log alone.
4. Compute V_true exactly using the simulator's hidden matrices.
5. Stash the per-seed residuals (estimate - true).

The plot shows the residual distribution per estimator (box + scatter), the
table reports mean residual + RMSE, and the CSV row populates the README
results-table.

Why this is a useful demonstration: in production you cannot measure V(target)
directly without deploying the new policy. The point is that IPS/SNIPS/DR
recover V(target) from logged behavior-policy data, with the textbook
variance/bias tradeoffs:

- IPS:   unbiased, high variance
- SNIPS: biased, lower variance via self-normalization
- DR:    lower variance than IPS when the reward model is even decent;
         keeps the IPS unbiasedness when either the propensity or the reward
         model is correct.

The reward model used here is "decent": true expected reward + Gaussian noise
(std=0.05). A real production reward model would be a small regressor trained
on the log itself.

Outputs:
- results/offline_eval.png
- results/offline_eval.csv (per-seed estimates + residuals)

No Claude API calls. Reproducible with --seed-base.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from nudge_bandit.bandits import EpsilonGreedy
from nudge_bandit.eval.offline import (
    collect_logs,
    dr_estimate,
    ips_estimate,
    snips_estimate,
    true_value,
)
from nudge_bandit.reward import UserSimulator
from nudge_bandit.types import LogEntry

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def make_target(sim: UserSimulator, weight: float):
    def target_action(entry: LogEntry) -> int:
        ut = entry.context.user_type_idx
        per_arm = (
            weight * sim.ctr_matrix[ut]
            + (1.0 - weight) * sim.retention_matrix[ut]
        )
        return int(per_arm.argmax())

    def target_propensity(entry: LogEntry) -> float:
        return 1.0 if entry.action.arm_id == target_action(entry) else 0.0

    return target_action, target_propensity


def make_decent_reward_model(
    sim: UserSimulator, weight: float, noise_std: float, noise_seed: int
) -> Callable[[LogEntry, int], float]:
    """True expected reward + per-(step, arm) Gaussian noise. Stand-in for a
    small regressor trained on the log."""

    def model(entry: LogEntry, arm: int) -> float:
        ut = entry.context.user_type_idx
        base = (
            weight * sim.ctr_matrix[ut, arm]
            + (1.0 - weight) * sim.retention_matrix[ut, arm]
        )
        rng = np.random.default_rng((noise_seed, entry.step, arm))
        return float(np.clip(base + rng.normal(0.0, noise_std), 0.0, 1.0))

    return model


def run_one(seed: int, weight: float, T: int, eps: float, noise_std: float):
    sim = UserSimulator(n_arms=5, n_user_types=4, seed=seed)
    behavior = EpsilonGreedy(n_arms=5, epsilon=eps, seed=seed + 1000)
    log = collect_logs(behavior, sim, T, weight)

    target_action, target_propensity = make_target(sim, weight)
    reward_model = make_decent_reward_model(sim, weight, noise_std, noise_seed=seed)

    v_true = true_value(log, sim, target_action, weight)
    v_ips = ips_estimate(log, target_propensity)
    v_snips = snips_estimate(log, target_propensity)
    v_dr = dr_estimate(log, target_propensity, target_action, reward_model)
    return v_true, v_ips, v_snips, v_dr


def summarize(residuals: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(residuals, dtype=np.float64)
    mean = float(arr.mean())
    rmse = float(np.sqrt((arr**2).mean()))
    std = float(arr.std(ddof=1))
    return mean, rmse, std


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-seeds", type=int, default=30)
    parser.add_argument("--seed-base", type=int, default=0)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--eps", type=float, default=0.3, help="behavior-policy exploration rate")
    parser.add_argument("--weight", type=float, default=1.0, help="reward weight on CTR")
    parser.add_argument("--noise-std", type=float, default=0.05, help="reward-model noise std")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)

    rows: list[dict] = []
    for s in range(args.seed_base, args.seed_base + args.n_seeds):
        v_true, v_ips, v_snips, v_dr = run_one(
            seed=s,
            weight=args.weight,
            T=args.steps,
            eps=args.eps,
            noise_std=args.noise_std,
        )
        rows.append(
            {
                "seed": s,
                "true_value": v_true,
                "ips": v_ips,
                "snips": v_snips,
                "dr": v_dr,
                "ips_err": v_ips - v_true,
                "snips_err": v_snips - v_true,
                "dr_err": v_dr - v_true,
            }
        )

    out_csv = RESULTS_DIR / "offline_eval.csv"
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    ips_err = [r["ips_err"] for r in rows]
    snips_err = [r["snips_err"] for r in rows]
    dr_err = [r["dr_err"] for r in rows]

    print(f"\nResults across {args.n_seeds} seeds (T={args.steps}, eps={args.eps}, w={args.weight})")
    print(f"  mean V_true:   {np.mean([r['true_value'] for r in rows]):.4f}")
    print(f"\nresidual = estimate - true_value")
    print(f"  {'Estimator':<8} {'mean':>10} {'rmse':>10} {'std':>10}")
    for name, err in [("IPS", ips_err), ("SNIPS", snips_err), ("DR", dr_err)]:
        m, rmse, std = summarize(err)
        print(f"  {name:<8} {m:>10.4f} {rmse:>10.4f} {std:>10.4f}")

    fig, ax = plt.subplots(figsize=(8, 5))
    data = [ips_err, snips_err, dr_err]
    labels = ["IPS", "SNIPS", "DR"]
    ax.boxplot(data, tick_labels=labels, showfliers=False, widths=0.5)
    rng = np.random.default_rng(0)
    for i, (vals, label) in enumerate(zip(data, labels)):
        jitter = rng.normal(0, 0.05, size=len(vals))
        ax.scatter(np.full(len(vals), i + 1) + jitter, vals, alpha=0.5, s=14)
    ax.axhline(0.0, linestyle="--", color="black", linewidth=0.8, alpha=0.7, label="zero error")
    ax.set_ylabel("estimate - V_true (per seed)")
    ax.set_title(
        f"Offline policy estimators on synthetic env (n_seeds={args.n_seeds}, T={args.steps})\n"
        f"behavior=EpsGreedy(eps={args.eps}), target=oracle, w={args.weight}, "
        f"reward-model noise std={args.noise_std}"
    )
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_png = RESULTS_DIR / "offline_eval.png"
    fig.savefig(out_png, dpi=150)

    print(f"\nplot -> {out_png}")
    print(f"csv  -> {out_csv}")


if __name__ == "__main__":
    main()
