"""Determinism + shape tests for UserSimulator."""

from __future__ import annotations

import numpy as np

from nudge_bandit.reward import UserSimulator, scalar_reward
from nudge_bandit.types import FEATURE_DIM


def test_simulator_is_deterministic_with_seed() -> None:
    sim_a = UserSimulator(n_arms=5, seed=42)
    sim_b = UserSimulator(n_arms=5, seed=42)
    for _ in range(50):
        ca = sim_a.sample_context()
        cb = sim_b.sample_context()
        assert ca.model_dump() == cb.model_dump()
        ra = sim_a.step(ca, arm=0)
        rb = sim_b.step(cb, arm=0)
        assert ra.click == rb.click
        assert ra.retention_proxy == rb.retention_proxy


def test_oracle_reward_upper_bounds_any_policy() -> None:
    sim = UserSimulator(n_arms=5, seed=0)
    rng = np.random.default_rng(0)
    weight = 0.5
    n = 2000
    oracle_total = 0.0
    random_total = 0.0
    for _ in range(n):
        ctx = sim.sample_context()
        oracle_total += sim.oracle_reward(ctx, weight)
        random_arm = int(rng.integers(0, sim.n_arms))
        # Use expected_reward to avoid sampling noise — oracle is an expected upper bound.
        random_total += sim.expected_reward(ctx, random_arm, weight)
    assert oracle_total >= random_total


def test_features_have_expected_dim() -> None:
    sim = UserSimulator(n_arms=5, seed=1)
    ctx = sim.sample_context()
    feats = ctx.to_features()
    assert feats.shape == (FEATURE_DIM,)
    assert np.isfinite(feats).all()


def test_scalar_reward_endpoints() -> None:
    sim = UserSimulator(n_arms=3, seed=0)
    ctx = sim.sample_context()
    r = sim.step(ctx, arm=0)
    assert scalar_reward(r, weight=1.0) == float(r.click)
    assert scalar_reward(r, weight=0.0) == r.retention_proxy
