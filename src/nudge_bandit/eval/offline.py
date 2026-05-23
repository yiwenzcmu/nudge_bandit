"""Offline policy evaluation estimators.

Given a log produced by a behavior policy mu (with known propensities), estimate
the value V(pi) of a target policy pi *without deploying it*. This is the
"can we trust this new policy before we ship it" question.

We support deterministic target policies, which is enough for the policies we
ship (LinUCB picks argmax of UCB; oracle picks argmax of true reward). For
deterministic pi: pi(a | x) = 1{a == pi(x)}, so target_propensity(entry) is 1
if the logged action matches what pi would have picked, else 0.

Estimators:

- IPS (inverse propensity scoring):
      V_IPS = (1/n) sum_i [pi(a_i|x_i) / mu(a_i|x_i)] * r_i
  Unbiased when mu has support over pi's actions; high variance when
  importance ratios are large.

- SNIPS (self-normalized IPS):
      V_SNIPS = sum_i (pi/mu)*r_i  /  sum_i (pi/mu)
  Biased but variance-reduced; the normalization cancels out the
  random-magnitude scaling of the importance weights.

- DR (doubly robust):
      V_DR = (1/n) sum_i [ r_hat(x_i, pi(x_i))
                          + (pi(a_i|x_i) / mu(a_i|x_i)) * (r_i - r_hat(x_i, a_i)) ]
  Requires a reward model r_hat(x, a). The model term anchors the estimate;
  the IPS-style correction de-biases it. Lower variance than IPS whenever
  r_hat is even mildly informative; still unbiased if either the propensity
  model or the reward model is correct (the "double robustness").

Reference: Dudik, Langford, Li 2011, "Doubly Robust Policy Evaluation and Learning".
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..bandits.base import Bandit
from ..reward import UserSimulator, scalar_reward
from ..types import Action, LogEntry


def collect_logs(
    bandit: Bandit,
    sim: UserSimulator,
    T: int,
    weight: float,
    contextual: bool = False,
) -> list[LogEntry]:
    """Run `bandit` on `sim` for T steps, returning a list of LogEntry rows.

    Each row carries the behavior-policy propensity needed for offline eval.
    Set `contextual=True` for bandits whose select/update need the feature vector.
    """
    log: list[LogEntry] = []
    for t in range(T):
        ctx = sim.sample_context()
        x = ctx.to_features() if contextual else None
        if contextual:
            arm, prop = bandit.select(context=x)
        else:
            arm, prop = bandit.select()
        reward = sim.step(ctx, arm)
        r = scalar_reward(reward, weight)
        if contextual:
            bandit.update(arm, r, context=x)
        else:
            bandit.update(arm, r)
        log.append(
            LogEntry(
                step=t,
                context=ctx,
                action=Action(arm_id=arm, propensity=prop),
                reward=reward,
                scalar_reward=r,
            )
        )
    return log


def ips_estimate(
    log: list[LogEntry],
    target_propensity: Callable[[LogEntry], float],
) -> float:
    """Inverse Propensity Scoring estimate of V(pi).

    Unbiased when target_propensity > 0 implies behavior-policy propensity > 0
    (the standard "support" assumption). Empty log returns 0.0.
    """
    n = len(log)
    if n == 0:
        return 0.0
    total = 0.0
    for entry in log:
        mu = entry.action.propensity
        if mu <= 0.0:
            continue  # Can't reweight; would divide by zero. Skip silently.
        pi = target_propensity(entry)
        total += (pi / mu) * entry.scalar_reward
    return total / n


def snips_estimate(
    log: list[LogEntry],
    target_propensity: Callable[[LogEntry], float],
) -> float:
    """Self-Normalized IPS — divide by sum of importance weights instead of n.

    Biased (the bias vanishes as n -> infty) but typically much lower variance,
    especially when a few entries have very small mu and dominate IPS.
    """
    if not log:
        return 0.0
    num = 0.0
    den = 0.0
    for entry in log:
        mu = entry.action.propensity
        if mu <= 0.0:
            continue
        w = target_propensity(entry) / mu
        num += w * entry.scalar_reward
        den += w
    return num / den if den > 0 else 0.0


def dr_estimate(
    log: list[LogEntry],
    target_propensity: Callable[[LogEntry], float],
    target_action: Callable[[LogEntry], int],
    reward_model: Callable[[LogEntry, int], float],
) -> float:
    """Doubly Robust estimate.

    For deterministic target policy:
        V_DR = (1/n) sum_i [ r_hat(x_i, pi(x_i))
                            + (pi(a_i|x_i) / mu(a_i|x_i)) * (r_i - r_hat(x_i, a_i)) ]

    `target_action(entry)` returns the arm pi would pick on entry.context.
    `reward_model(entry, arm)` returns r_hat(entry.context, arm).
    """
    n = len(log)
    if n == 0:
        return 0.0
    total = 0.0
    for entry in log:
        a_pi = target_action(entry)
        a_logged = entry.action.arm_id
        r_hat_pi = reward_model(entry, a_pi)
        mu = entry.action.propensity
        if mu > 0.0:
            pi = target_propensity(entry)
            r_hat_logged = reward_model(entry, a_logged)
            correction = (pi / mu) * (entry.scalar_reward - r_hat_logged)
        else:
            correction = 0.0
        total += r_hat_pi + correction
    return total / n


def true_value(
    log: list[LogEntry],
    sim: UserSimulator,
    target_action: Callable[[LogEntry], int],
    weight: float,
) -> float:
    """Ground-truth V(pi) on the empirical context distribution of the log.

    Uses sim.expected_reward — only callable when we own the simulator.
    Lives here as the canonical reference value the estimators are evaluated against.
    """
    if not log:
        return 0.0
    return float(
        np.mean([sim.expected_reward(e.context, target_action(e), weight) for e in log])
    )
