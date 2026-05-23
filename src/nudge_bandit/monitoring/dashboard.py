"""Streamlit monitoring dashboard.

Four panels matched to what a Monetization team would actually watch in
production:

1. Arm-pull share over time   — is the bandit actually exploiting, or stuck
                                  in exploration?
2. Cumulative regret curve    — how far behind the oracle is each policy?
                                  (proxy for "money left on the table")
3. Reward distribution per arm — is the winning arm winning by a lot, or by
                                  noise? are any arms below house odds?
4. Auditor scores per arm     — independent rule-based check on copy quality.
                                  catches the failure mode where the bandit
                                  drives clicks with manipulative copy.

The dashboard runs a fresh simulation on each render with user-controllable
parameters (T, eps, seed, weight). That gives a live demo without requiring
committed run files. Production teams would replace the in-process simulation
with a read from their experiment-logs warehouse.

Run with:
    streamlit run src/nudge_bandit/monitoring/dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from nudge_bandit.bandits import EpsilonGreedy, LinUCB, ThompsonSampling
from nudge_bandit.eval.copy_auditor import CopyAuditor
from nudge_bandit.reward import UserSimulator, scalar_reward
from nudge_bandit.types import FEATURE_DIM, CopyVariant

CATALOG_PATH = Path(__file__).resolve().parents[3] / "results" / "catalog.json"


def _run_one(
    bandit_name: str,
    sim_seed: int,
    n_arms: int,
    n_user_types: int,
    T: int,
    weight: float,
    epsilon: float,
    alpha: float,
):
    """Run one bandit-on-simulator trace, return per-step records."""
    sim = UserSimulator(n_arms=n_arms, n_user_types=n_user_types, seed=sim_seed)
    if bandit_name == "EpsilonGreedy":
        bandit = EpsilonGreedy(n_arms=n_arms, epsilon=epsilon, seed=sim_seed + 1000)
        contextual = False
    elif bandit_name == "Thompson":
        bandit = ThompsonSampling(n_arms=n_arms, seed=sim_seed + 1000)
        contextual = False
    elif bandit_name == "LinUCB":
        # UserContext.to_features() always returns FEATURE_DIM regardless of how many
        # user_types are active in this run (one-hot is sized to all USER_TYPES).
        bandit = LinUCB(n_arms=n_arms, n_features=FEATURE_DIM, alpha=alpha)
        contextual = True
    else:
        raise ValueError(bandit_name)

    rows = []
    cum_regret = 0.0
    for t in range(T):
        ctx = sim.sample_context()
        x = ctx.to_features() if contextual else None
        if contextual:
            arm, _prop = bandit.select(context=x)
        else:
            arm, _prop = bandit.select()
        reward = sim.step(ctx, arm)
        r = scalar_reward(reward, weight)
        if contextual:
            bandit.update(arm, r, context=x)
        else:
            bandit.update(arm, r)
        oracle = sim.oracle_reward(ctx, weight)
        regret = oracle - sim.expected_reward(ctx, arm, weight)
        cum_regret += regret
        rows.append(
            {
                "step": t,
                "bandit": bandit_name,
                "arm": int(arm),
                "user_type": ctx.user_type,
                "reward": float(r),
                "regret_step": float(regret),
                "cum_regret": float(cum_regret),
            }
        )
    return pd.DataFrame(rows)


def _load_catalog() -> list[CopyVariant]:
    if not CATALOG_PATH.exists():
        return []
    raw = json.loads(CATALOG_PATH.read_text())
    return [CopyVariant(**entry) for entry in raw]


def _audit_catalog(catalog: list[CopyVariant]) -> pd.DataFrame:
    auditor = CopyAuditor()
    rows = []
    for v in catalog:
        score = auditor.score(v)
        rows.append(
            {
                "arm_id": v.arm_id,
                "brief_name": v.brief_name or "",
                "style": v.style,
                "headline": v.headline if v.headline else "(empty)",
                "clarity": score.clarity if score else None,
                "on_brand": score.on_brand if score else None,
                "manipulativeness": score.manipulativeness if score else None,
                "rationale": "; ".join(score.rationale) if score and score.rationale else "",
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    st.set_page_config(page_title="NudgeBandit", layout="wide")
    st.title("NudgeBandit — live monitoring")
    st.caption(
        "Four-panel view of a contextual bandit running on a synthetic env. "
        "Rule-based copy auditor runs independently against the curated catalog."
    )

    with st.sidebar:
        st.header("Run config")
        T = st.slider("Steps (T)", 200, 5000, 2000, step=200)
        n_arms = st.slider("Arms", 2, 20, 5)
        n_user_types = st.slider("User types", 1, 4, 4)
        weight = st.slider("Reward weight on CTR (1=CTR-only, 0=retention-only)", 0.0, 1.0, 0.5, 0.05)
        epsilon = st.slider("EpsGreedy ε", 0.0, 0.5, 0.1, 0.01)
        alpha = st.slider("LinUCB α", 0.1, 3.0, 1.0, 0.1)
        seed = st.number_input("Seed", min_value=0, max_value=10_000, value=0, step=1)
        bandits = st.multiselect(
            "Bandits",
            ["EpsilonGreedy", "Thompson", "LinUCB"],
            default=["EpsilonGreedy", "Thompson", "LinUCB"],
        )

    if not bandits:
        st.warning("Pick at least one bandit in the sidebar.")
        return

    with st.spinner("Running bandits…"):
        traces = pd.concat(
            [
                _run_one(
                    bandit_name=b,
                    sim_seed=int(seed),
                    n_arms=n_arms,
                    n_user_types=n_user_types,
                    T=T,
                    weight=weight,
                    epsilon=epsilon,
                    alpha=alpha,
                )
                for b in bandits
            ],
            ignore_index=True,
        )

    col1, col2 = st.columns(2)

    # ----- Panel 1: arm-pull share over time --------------------------------
    with col1:
        st.subheader("Arm-pull share (cumulative)")
        bin_size = max(1, T // 50)
        traces["bin"] = (traces["step"] // bin_size) * bin_size
        share = (
            traces.groupby(["bandit", "bin", "arm"]).size().reset_index(name="count")
        )
        totals = share.groupby(["bandit", "bin"])["count"].transform("sum")
        share["share"] = share["count"] / totals
        chart = (
            alt.Chart(share)
            .mark_area()
            .encode(
                x=alt.X("bin:Q", title="step"),
                y=alt.Y("share:Q", stack="normalize", title="arm-pull share"),
                color=alt.Color("arm:N", scale=alt.Scale(scheme="tableau10")),
                facet=alt.Facet("bandit:N", columns=1),
            )
            .properties(height=140)
            .resolve_scale(y="independent")
        )
        st.altair_chart(chart, use_container_width=True)

    # ----- Panel 2: cumulative regret ---------------------------------------
    with col2:
        st.subheader("Cumulative regret vs oracle")
        regret_chart = (
            alt.Chart(traces)
            .mark_line()
            .encode(
                x=alt.X("step:Q", title="step"),
                y=alt.Y("cum_regret:Q", title="cumulative regret"),
                color=alt.Color("bandit:N"),
            )
            .properties(height=420)
        )
        st.altair_chart(regret_chart, use_container_width=True)
        st.caption(
            "Lower is better. LinUCB should bend below the non-contextual baselines on "
            "the heterogeneous env (n_user_types > 1)."
        )

    col3, col4 = st.columns(2)

    # ----- Panel 3: per-arm reward distribution -----------------------------
    with col3:
        st.subheader("Per-arm reward distribution")
        # Use the LinUCB trace by default (the one we ship); fall back to the first.
        focus_bandit = "LinUCB" if "LinUCB" in bandits else bandits[0]
        focus = traces[traces["bandit"] == focus_bandit]
        boxplot = (
            alt.Chart(focus)
            .mark_boxplot()
            .encode(
                x=alt.X("arm:O", title="arm"),
                y=alt.Y("reward:Q", title="scalar reward"),
                color=alt.Color("arm:N", scale=alt.Scale(scheme="tableau10")),
            )
            .properties(height=380, title=f"{focus_bandit} — reward per arm")
        )
        st.altair_chart(boxplot, use_container_width=True)

    # ----- Panel 4: auditor scores ------------------------------------------
    with col4:
        st.subheader("Copy auditor scores (rule-based)")
        catalog = _load_catalog()
        if not catalog:
            st.info(
                "No `results/catalog.json` found. Run the curation step (or "
                "scripts/02_llm_quality_check.py with a real Claude API key) "
                "to populate it."
            )
        else:
            audit_df = _audit_catalog(catalog)
            scored = audit_df.dropna(subset=["clarity"]).copy()
            higher_better = scored.melt(
                id_vars=["arm_id", "style"],
                value_vars=["clarity", "on_brand"],
                var_name="dimension",
                value_name="score",
            )
            lower_better = scored.melt(
                id_vars=["arm_id", "style"],
                value_vars=["manipulativeness"],
                var_name="dimension",
                value_name="score",
            )
            # Two charts so each dimension's color scale matches its semantics:
            # 1) clarity/on_brand: high=green
            # 2) manipulativeness: low=green (reversed domain flips the scheme)
            hb_chart = (
                alt.Chart(higher_better)
                .mark_rect()
                .encode(
                    x=alt.X("arm_id:O", title="arm"),
                    y=alt.Y("dimension:N", title=""),
                    color=alt.Color(
                        "score:Q",
                        scale=alt.Scale(scheme="redyellowgreen", domain=[1, 5]),
                        legend=alt.Legend(title="score (higher = better)"),
                    ),
                    tooltip=["arm_id", "style", "dimension", "score"],
                )
                .properties(height=120)
            )
            lb_chart = (
                alt.Chart(lower_better)
                .mark_rect()
                .encode(
                    x=alt.X("arm_id:O", title="arm"),
                    y=alt.Y("dimension:N", title=""),
                    color=alt.Color(
                        "score:Q",
                        scale=alt.Scale(scheme="redyellowgreen", domain=[5, 1]),
                        legend=alt.Legend(title="score (lower = better)"),
                    ),
                    tooltip=["arm_id", "style", "dimension", "score"],
                )
                .properties(height=80)
            )
            st.altair_chart(hb_chart, use_container_width=True)
            st.altair_chart(lb_chart, use_container_width=True)
            st.caption(
                "Green is clean in both charts. Top: clarity + on_brand (higher = better). "
                "Bottom: manipulativeness (lower = better; scale is intentionally reversed)."
            )

    # ----- Catalog inspection table -----------------------------------------
    st.divider()
    st.subheader("Catalog (curated copy variants)")
    catalog = _load_catalog()
    if catalog:
        audit_df = _audit_catalog(catalog)
        st.dataframe(audit_df, use_container_width=True, hide_index=True)
    else:
        st.info("No catalog file found.")


if __name__ == "__main__":
    main()
