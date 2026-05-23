"""IPS / SNIPS / DR should estimate target-policy value within tolerance of
ground truth on the synthetic env, with the textbook variance/MSE relationships
holding across seeds.

Behavior policy: non-contextual EpsilonGreedy(eps=0.3). High exploration so the
support assumption (mu(a|x) > 0 for every action the target picks) is easily
met — mu_min = eps/K = 0.06.

Target policy: per-user-type oracle (argmax of expected reward given the
hidden simulator matrices). Deterministic.
"""

from __future__ import annotations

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


def _make_target(sim: UserSimulator, weight: float):
    """Return (target_action, target_propensity) callables for the per-user-type oracle."""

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


def _exact_reward_model(sim: UserSimulator, weight: float):
    def model(entry: LogEntry, arm: int) -> float:
        ut = entry.context.user_type_idx
        return float(
            weight * sim.ctr_matrix[ut, arm]
            + (1.0 - weight) * sim.retention_matrix[ut, arm]
        )

    return model


def _noisy_reward_model(sim: UserSimulator, weight: float, noise_std: float, noise_seed: int):
    """Decent-but-imperfect reward model: true expected reward + per-(step,arm) Gaussian noise."""
    base = _exact_reward_model(sim, weight)

    def model(entry: LogEntry, arm: int) -> float:
        # Deterministic noise tied to (step, arm) so the test is reproducible.
        rng = np.random.default_rng((noise_seed, entry.step, arm))
        return float(np.clip(base(entry, arm) + rng.normal(0.0, noise_std), 0.0, 1.0))

    return model


def _run_eval(seed: int, weight: float = 1.0, T: int = 3000, eps: float = 0.3):
    sim = UserSimulator(n_arms=5, n_user_types=4, seed=seed)
    behavior = EpsilonGreedy(n_arms=5, epsilon=eps, seed=seed + 1000)
    log = collect_logs(behavior, sim, T, weight)
    return sim, log


def test_ips_within_tolerance_of_ground_truth() -> None:
    """IPS is unbiased; with T=3000 and eps=0.3 the estimate should land
    within absolute 0.03 of ground truth (true value ~0.20 for w=1)."""
    weight = 1.0
    sim, log = _run_eval(seed=0, weight=weight, T=3000, eps=0.3)
    target_action, target_propensity = _make_target(sim, weight)

    v_true = true_value(log, sim, target_action, weight)
    v_ips = ips_estimate(log, target_propensity)

    assert v_true > 0.10, f"sanity: oracle CTR should be well above 0; got {v_true}"
    err = abs(v_ips - v_true)
    assert err < 0.03, f"IPS={v_ips:.4f} vs true={v_true:.4f}, abs err {err:.4f} exceeds 0.03"


def test_snips_lower_variance_than_ips() -> None:
    """Across seeds, SNIPS estimates should cluster more tightly than IPS."""
    weight = 1.0
    seeds = list(range(20))
    ips_estimates: list[float] = []
    snips_estimates: list[float] = []
    for s in seeds:
        sim, log = _run_eval(seed=s, weight=weight, T=2000, eps=0.3)
        _, target_propensity = _make_target(sim, weight)
        ips_estimates.append(ips_estimate(log, target_propensity))
        snips_estimates.append(snips_estimate(log, target_propensity))

    var_ips = float(np.var(ips_estimates, ddof=1))
    var_snips = float(np.var(snips_estimates, ddof=1))
    assert var_snips < var_ips, (
        f"SNIPS variance {var_snips:.6f} should be < IPS variance {var_ips:.6f}"
    )


def test_dr_better_than_ips_when_reward_model_is_decent() -> None:
    """DR with a 'decent' (true + noise) reward model should beat IPS in MSE
    over multiple seeds."""
    weight = 1.0
    seeds = list(range(20))
    sq_ips: list[float] = []
    sq_dr: list[float] = []
    for s in seeds:
        sim, log = _run_eval(seed=s, weight=weight, T=2000, eps=0.3)
        target_action, target_propensity = _make_target(sim, weight)
        reward_model = _noisy_reward_model(sim, weight, noise_std=0.05, noise_seed=s)

        v_true = true_value(log, sim, target_action, weight)
        v_ips = ips_estimate(log, target_propensity)
        v_dr = dr_estimate(log, target_propensity, target_action, reward_model)

        sq_ips.append((v_ips - v_true) ** 2)
        sq_dr.append((v_dr - v_true) ** 2)

    mse_ips = float(np.mean(sq_ips))
    mse_dr = float(np.mean(sq_dr))
    assert mse_dr < mse_ips, (
        f"DR MSE {mse_dr:.6f} should be < IPS MSE {mse_ips:.6f} when reward model is decent"
    )
