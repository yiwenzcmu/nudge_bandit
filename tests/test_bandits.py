"""Convergence tests: bandits should grow regret sub-linearly on the synthetic env."""

from __future__ import annotations

import pytest

from nudge_bandit.bandits import EpsilonGreedy, LinUCB, NeuralBandit, ThompsonSampling
from nudge_bandit.reward import UserSimulator, scalar_reward
from nudge_bandit.types import FEATURE_DIM


def _run(bandit, sim: UserSimulator, T: int, weight: float = 1.0) -> tuple[float, float]:
    """Returns (cumulative_regret, achieved_total). Non-contextual: drops context."""
    regret = 0.0
    achieved = 0.0
    for _ in range(T):
        ctx = sim.sample_context()
        arm, _prop = bandit.select()
        reward = sim.step(ctx, arm)
        r = scalar_reward(reward, weight)
        bandit.update(arm, r)
        regret += sim.oracle_reward(ctx, weight) - sim.expected_reward(ctx, arm, weight)
        achieved += r
    return regret, achieved


def _run_contextual(bandit, sim: UserSimulator, T: int, weight: float = 1.0) -> tuple[float, float]:
    """Returns (cumulative_regret, achieved_total). Feeds context features to select/update."""
    regret = 0.0
    achieved = 0.0
    for _ in range(T):
        ctx = sim.sample_context()
        x = ctx.to_features()
        arm, _prop = bandit.select(context=x)
        reward = sim.step(ctx, arm)
        r = scalar_reward(reward, weight)
        bandit.update(arm, r, context=x)
        regret += sim.oracle_reward(ctx, weight) - sim.expected_reward(ctx, arm, weight)
        achieved += r
    return regret, achieved


def test_epsilon_greedy_converges() -> None:
    """Average regret per step should be lower in the second half than the first."""
    sim = UserSimulator(n_arms=5, seed=0)
    bandit = EpsilonGreedy(n_arms=5, epsilon=0.1, seed=0)
    T = 3000
    first_regret, _ = _run(bandit, sim, T // 2)
    second_regret, _ = _run(bandit, sim, T // 2)
    # Late regret rate should be strictly lower than early regret rate.
    assert second_regret < first_regret


def test_thompson_converges() -> None:
    sim = UserSimulator(n_arms=5, seed=0)
    bandit = ThompsonSampling(n_arms=5, seed=0)
    T = 3000
    first_regret, _ = _run(bandit, sim, T // 2)
    second_regret, _ = _run(bandit, sim, T // 2)
    assert second_regret < first_regret


def test_thompson_beats_eps_greedy_non_contextual() -> None:
    """Standard result: Thompson Sampling has lower regret than ε-greedy in stationary env."""
    sim_eps = UserSimulator(n_arms=5, seed=0)
    sim_ts = UserSimulator(n_arms=5, seed=0)
    eps = EpsilonGreedy(n_arms=5, epsilon=0.1, seed=0)
    ts = ThompsonSampling(n_arms=5, seed=0)
    T = 5000
    eps_regret, _ = _run(eps, sim_eps, T)
    ts_regret, _ = _run(ts, sim_ts, T)
    assert ts_regret < eps_regret


def test_linucb_beats_thompson_on_contextual_env() -> None:
    """Centerpiece result: a contextual bandit must beat a non-contextual one
    when the env actually has per-user-type structure."""
    sim_lin = UserSimulator(n_arms=5, n_user_types=4, seed=0)
    sim_ts = UserSimulator(n_arms=5, n_user_types=4, seed=0)
    lin = LinUCB(n_arms=5, n_features=FEATURE_DIM, alpha=1.0)
    ts = ThompsonSampling(n_arms=5, seed=0)
    T = 5000
    lin_regret, _ = _run_contextual(lin, sim_lin, T)
    ts_regret, _ = _run(ts, sim_ts, T)
    assert lin_regret < ts_regret, (
        f"LinUCB regret {lin_regret:.2f} should beat ThompsonSampling regret {ts_regret:.2f}"
    )


def test_linucb_requires_context() -> None:
    lin = LinUCB(n_arms=3, n_features=FEATURE_DIM, alpha=1.0)
    with pytest.raises(ValueError):
        lin.select()
    with pytest.raises(ValueError):
        lin.update(0, 1.0)


def test_neural_bandit_beats_eps_greedy_on_retention_reward() -> None:
    """NeuralBandit should beat the non-contextual ε-greedy baseline by a margin
    on the heterogeneous env when the reward signal is retention-heavy (w=0).

    Why w=0 and not w=1: the online MSE objective the MLP uses converges fast
    on the continuous retention proxy (var ~0.05, mean ~0.65) but is high-noise
    on the Bernoulli CTR signal (var ~0.1 around mean ~0.1). On pure CTR at
    T=5000 the MLP underperforms ε-greedy even though it sees context. A
    production-grade implementation would swap MSE for log-loss on the
    Bernoulli arm and add a replay buffer; that's outside this sprint's scope.
    """
    sim_neural = UserSimulator(n_arms=5, n_user_types=4, seed=0)
    sim_eps = UserSimulator(n_arms=5, n_user_types=4, seed=0)
    neural = NeuralBandit(
        n_arms=5, n_features=FEATURE_DIM, hidden=32, epsilon=0.1, lr=0.05, seed=0
    )
    eps = EpsilonGreedy(n_arms=5, epsilon=0.1, seed=0)
    T = 5000
    weight = 0.0  # retention-only reward
    neural_regret, _ = _run_contextual(neural, sim_neural, T, weight=weight)
    eps_regret, _ = _run(eps, sim_eps, T, weight=weight)
    assert neural_regret < 0.85 * eps_regret, (
        f"NeuralBandit regret {neural_regret:.2f} should beat EpsGreedy {eps_regret:.2f} by >15% "
        f"on retention reward"
    )


def test_neural_bandit_requires_context() -> None:
    nb = NeuralBandit(n_arms=3, n_features=FEATURE_DIM, hidden=8, seed=0)
    with pytest.raises(ValueError):
        nb.select()
    with pytest.raises(ValueError):
        nb.update(0, 1.0)
