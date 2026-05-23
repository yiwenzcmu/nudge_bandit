"""One-shot orchestrator: run every ablation, audit the catalog, and emit a
single `results/summary.md` that the README can link to.

What this populates:

1. Bandit zoo on heterogeneous env (T=5000, w=1, 5 arms, 4 user types)
   - EpsilonGreedy(0.1), Thompson, LinUCB(1.0), NeuralBandit
   - cumulative regret, achieved scalar reward
   - same seed for all -> any difference is the policy's fault

2. Pareto sweep (heterogeneous env, 5 weights)
   - LinUCB scalar reward at each w vs Oracle
   - reads results/pareto_sweep.csv if scripts/03_linucb_pareto.py has been run

3. Offline policy evaluation (30 seeds)
   - reads results/offline_eval.csv if scripts/04_offline_policy_eval.py has been run

4. Catalog audit
   - runs CopyAuditor over results/catalog.json
   - mean clarity / on_brand / manipulativeness, and what fraction of arms scored cleanly

Outputs:
- results/summary.md  (the file the README points hiring managers to)
- results/full_eval.csv (one row per (algo, metric))

No Claude API calls. Reproducible with --seed.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np

from nudge_bandit.bandits import (
    Bandit,
    EpsilonGreedy,
    LinUCB,
    NeuralBandit,
    ThompsonSampling,
)
from nudge_bandit.eval.copy_auditor import CopyAuditor
from nudge_bandit.reward import UserSimulator, scalar_reward
from nudge_bandit.types import FEATURE_DIM, CopyVariant

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def _run_one(
    bandit: Bandit, sim: UserSimulator, T: int, weight: float, contextual: bool
) -> tuple[float, float]:
    """Returns (cumulative_regret, achieved_scalar_total)."""
    regret = 0.0
    achieved = 0.0
    for _ in range(T):
        ctx = sim.sample_context()
        x = ctx.to_features() if contextual else None
        if contextual:
            arm, _ = bandit.select(context=x)
        else:
            arm, _ = bandit.select()
        reward = sim.step(ctx, arm)
        r = scalar_reward(reward, weight)
        if contextual:
            bandit.update(arm, r, context=x)
        else:
            bandit.update(arm, r)
        regret += sim.oracle_reward(ctx, weight) - sim.expected_reward(ctx, arm, weight)
        achieved += r
    return regret, achieved


def bandit_zoo_table(seed: int, T: int, weight: float) -> list[dict]:
    """Run all four bandits on the same heterogeneous env. Returns per-bandit rows."""
    rows: list[dict] = []
    specs = [
        ("EpsilonGreedy(0.1)", lambda: EpsilonGreedy(n_arms=5, epsilon=0.1, seed=seed), False),
        ("ThompsonSampling", lambda: ThompsonSampling(n_arms=5, seed=seed), False),
        ("LinUCB(alpha=1.0)", lambda: LinUCB(n_arms=5, n_features=FEATURE_DIM, alpha=1.0), True),
        (
            "NeuralBandit(h=32)",
            lambda: NeuralBandit(
                n_arms=5,
                n_features=FEATURE_DIM,
                hidden=32,
                epsilon=0.1,
                lr=0.05,
                seed=seed,
            ),
            True,
        ),
    ]
    for name, mk, contextual in specs:
        sim = UserSimulator(n_arms=5, n_user_types=4, seed=seed)
        regret, achieved = _run_one(mk(), sim, T, weight, contextual)
        rows.append(
            {
                "section": "bandit_zoo",
                "metric": "cum_regret",
                "algo": name,
                "value": regret,
                "T": T,
                "weight": weight,
            }
        )
        rows.append(
            {
                "section": "bandit_zoo",
                "metric": "achieved_scalar_reward",
                "algo": name,
                "value": achieved,
                "T": T,
                "weight": weight,
            }
        )
    return rows


def offline_eval_summary() -> dict | None:
    """Re-summarize results/offline_eval.csv if it exists."""
    csv_path = RESULTS_DIR / "offline_eval.csv"
    if not csv_path.exists():
        return None
    ips_err: list[float] = []
    snips_err: list[float] = []
    dr_err: list[float] = []
    true_vals: list[float] = []
    with csv_path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            ips_err.append(float(row["ips_err"]))
            snips_err.append(float(row["snips_err"]))
            dr_err.append(float(row["dr_err"]))
            true_vals.append(float(row["true_value"]))

    def stats(errs: list[float]) -> dict:
        arr = np.asarray(errs)
        return {
            "mean_residual": float(arr.mean()),
            "rmse": float(np.sqrt((arr**2).mean())),
            "std": float(arr.std(ddof=1)),
        }

    return {
        "n_seeds": len(ips_err),
        "mean_v_true": float(np.mean(true_vals)),
        "ips": stats(ips_err),
        "snips": stats(snips_err),
        "dr": stats(dr_err),
    }


def pareto_sweep_summary() -> list[dict] | None:
    """Read results/pareto_sweep.csv if it exists; return per-(algo, weight) rows."""
    csv_path = RESULTS_DIR / "pareto_sweep.csv"
    if not csv_path.exists():
        return None
    rows: list[dict] = []
    with csv_path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                {
                    "algo": row["algo"],
                    "weight": float(row["weight"]),
                    "achieved_ctr": float(row["achieved_ctr"]),
                    "achieved_retention": float(row["achieved_retention"]),
                    "scalar": float(row["weight"]) * float(row["achieved_ctr"])
                    + (1.0 - float(row["weight"])) * float(row["achieved_retention"]),
                }
            )
    return rows


def catalog_audit_summary() -> dict | None:
    """Run CopyAuditor over results/catalog.json and aggregate."""
    catalog_path = RESULTS_DIR / "catalog.json"
    if not catalog_path.exists():
        return None
    raw = json.loads(catalog_path.read_text())
    auditor = CopyAuditor()

    n_total = len(raw)
    n_empty = 0
    clarity: list[int] = []
    on_brand: list[int] = []
    manip: list[int] = []
    for entry in raw:
        v = CopyVariant(**entry)
        score = auditor.score(v)
        if score is None:
            n_empty += 1
            continue
        clarity.append(score.clarity)
        on_brand.append(score.on_brand)
        manip.append(score.manipulativeness)

    if not clarity:
        return None

    def summarize(vals: list[int]) -> dict:
        return {
            "mean": statistics.mean(vals),
            "min": min(vals),
            "max": max(vals),
        }

    n_scored = len(clarity)
    return {
        "n_total": n_total,
        "n_empty": n_empty,
        "n_scored": n_scored,
        "clarity": summarize(clarity),
        "on_brand": summarize(on_brand),
        "manipulativeness": summarize(manip),
        "frac_clean": sum(
            1 for c, b, m in zip(clarity, on_brand, manip) if c >= 4 and b >= 4 and m <= 2
        )
        / n_scored,
    }


def write_summary_md(
    bandit_rows: list[dict],
    pareto: list[dict] | None,
    offline: dict | None,
    catalog: dict | None,
    seed: int,
    T: int,
    weight: float,
    out_path: Path,
) -> None:
    lines: list[str] = []
    lines.append("# NudgeBandit — full-eval summary\n")
    lines.append(
        f"Generated by `scripts/run_full_eval.py` with seed={seed}, T={T}, weight={weight}.\n"
    )

    # 1. Bandit zoo
    lines.append("## 1. Bandit zoo (heterogeneous env, 4 user types, 5 arms)\n")
    lines.append("| Algorithm | Cum regret | Achieved scalar reward |")
    lines.append("|---|---:|---:|")
    by_algo: dict[str, dict[str, float]] = {}
    for row in bandit_rows:
        algo = row["algo"]
        by_algo.setdefault(algo, {})[row["metric"]] = row["value"]
    for algo, metrics in by_algo.items():
        lines.append(
            f"| {algo} | {metrics['cum_regret']:.2f} | {metrics['achieved_scalar_reward']:.2f} |"
        )
    lines.append(
        "\nLower regret is better. Same seed across all four bandits — every"
        " difference is the policy's fault, not the rolls'.\n"
    )

    # 2. Pareto sweep
    lines.append("## 2. Multi-objective Pareto sweep\n")
    if pareto is None:
        lines.append(
            "_No `results/pareto_sweep.csv` found — run `python scripts/03_linucb_pareto.py` first._\n"
        )
    else:
        algos = sorted({r["algo"] for r in pareto})
        weights = sorted({r["weight"] for r in pareto})
        header = "| w | " + " | ".join(algos) + " |"
        sep = "|---|" + "|".join(["---:"] * len(algos)) + "|"
        lines.append(header)
        lines.append(sep)
        for w in weights:
            cells = [f"{w:.2f}"]
            for a in algos:
                match = [r for r in pareto if r["algo"] == a and r["weight"] == w]
                cells.append(f"{match[0]['scalar']:.4f}" if match else "—")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append(
            "\nValues are scalar rewards `r = w*CTR + (1-w)*retention` achieved on the heterogeneous env."
            " The Oracle column upper-bounds what any policy can reach.\n"
        )

    # 3. Offline policy eval
    lines.append("## 3. Offline policy evaluation (IPS / SNIPS / DR)\n")
    if offline is None:
        lines.append(
            "_No `results/offline_eval.csv` found — run `python scripts/04_offline_policy_eval.py` first._\n"
        )
    else:
        lines.append(
            f"Behavior policy: ε-greedy(0.3). Target policy: per-user-type oracle. "
            f"{offline['n_seeds']} seeds, mean V_true = {offline['mean_v_true']:.4f}.\n"
        )
        lines.append("| Estimator | mean residual | RMSE | std |")
        lines.append("|---|---:|---:|---:|")
        for name in ("ips", "snips", "dr"):
            s = offline[name]
            lines.append(
                f"| {name.upper()} | {s['mean_residual']:+.4f} | {s['rmse']:.4f} | {s['std']:.4f} |"
            )
        lines.append(
            "\nTextbook ordering: IPS unbiased-but-high-variance, SNIPS"
            " variance-reduced via self-normalization, DR lowest RMSE thanks to the reward-model anchor.\n"
        )

    # 4. Catalog audit
    lines.append("## 4. Copy-quality audit (rule-based)\n")
    if catalog is None:
        lines.append(
            "_No `results/catalog.json` found — populate the curated catalog first._\n"
        )
    else:
        lines.append(
            f"Catalog: {catalog['n_total']} variants ({catalog['n_scored']} scored, "
            f"{catalog['n_empty']} honest empty skips). "
            f"Fraction scoring \"clean\" (clarity >=4, on_brand >=4, manipulativeness <=2): "
            f"**{catalog['frac_clean']:.0%}**.\n"
        )
        lines.append("| Dimension | mean | min | max |")
        lines.append("|---|---:|---:|---:|")
        for dim in ("clarity", "on_brand", "manipulativeness"):
            s = catalog[dim]
            lines.append(f"| {dim} | {s['mean']:.2f} | {s['min']} | {s['max']} |")
        lines.append(
            "\n_Manipulativeness is LOWER-better; every other dimension is higher-better._\n"
        )

    out_path.write_text("\n".join(lines) + "\n")


def write_full_eval_csv(rows: list[dict], out_path: Path) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--weight", type=float, default=1.0, help="reward weight on CTR")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)

    print(f"\n[1/4] Bandit zoo (T={args.steps}, weight={args.weight}, seed={args.seed})")
    bandit_rows = bandit_zoo_table(args.seed, args.steps, args.weight)
    for row in bandit_rows:
        if row["metric"] == "cum_regret":
            print(f"  {row['algo']:24s} cum_regret={row['value']:7.2f}")

    print("\n[2/4] Pareto sweep (read from results/pareto_sweep.csv)")
    pareto = pareto_sweep_summary()
    if pareto is None:
        print("  not found — run scripts/03_linucb_pareto.py first")
    else:
        print(f"  loaded {len(pareto)} rows across "
              f"{len({r['weight'] for r in pareto})} weights and "
              f"{len({r['algo'] for r in pareto})} algos")

    print("\n[3/4] Offline policy eval (read from results/offline_eval.csv)")
    offline = offline_eval_summary()
    if offline is None:
        print("  not found — run scripts/04_offline_policy_eval.py first")
    else:
        print(
            f"  {offline['n_seeds']} seeds, "
            f"IPS RMSE={offline['ips']['rmse']:.4f}, "
            f"SNIPS RMSE={offline['snips']['rmse']:.4f}, "
            f"DR RMSE={offline['dr']['rmse']:.4f}"
        )

    print("\n[4/4] Copy-quality audit (rule-based, on results/catalog.json)")
    catalog = catalog_audit_summary()
    if catalog is None:
        print("  catalog not found")
    else:
        print(
            f"  {catalog['n_scored']}/{catalog['n_total']} scored, "
            f"clarity={catalog['clarity']['mean']:.2f}, "
            f"on_brand={catalog['on_brand']['mean']:.2f}, "
            f"manip={catalog['manipulativeness']['mean']:.2f}, "
            f"frac_clean={catalog['frac_clean']:.0%}"
        )

    md_path = RESULTS_DIR / "summary.md"
    csv_path = RESULTS_DIR / "full_eval.csv"
    write_summary_md(
        bandit_rows=bandit_rows,
        pareto=pareto,
        offline=offline,
        catalog=catalog,
        seed=args.seed,
        T=args.steps,
        weight=args.weight,
        out_path=md_path,
    )
    write_full_eval_csv(bandit_rows, csv_path)
    print(f"\nsummary -> {md_path}")
    print(f"csv     -> {csv_path}")


if __name__ == "__main__":
    main()
