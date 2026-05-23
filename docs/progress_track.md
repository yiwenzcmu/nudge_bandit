# NudgeBandit — 1-week sprint progress log

Started: 2026-05-21

## Day 1 — scaffolding + non-contextual bandits  ✓ done 2026-05-21
- [x] Repo scaffolded, `pip install -e ".[eval,monitor,dev]"` clean (Python 3.12)
- [x] `UserSimulator.sample_context`, `step`, `oracle_reward`, `expected_reward` implemented
- [x] `UserContext.to_features` implemented (one-hot user_type + normalized numerics, dim 7)
- [x] `EpsilonGreedy.select` / `update` implemented (with exact propensity for IPS)
- [x] `ThompsonSampling.select` / `update` implemented (Beta-Bernoulli, fractional update for continuous rewards)
- [x] 2-panel regret plot at `results/bandit_comparison.png`: homogeneous env shows sub-linear, heterogeneous shows linear (motivates LinUCB in Day 3)
- [x] Tests: 7 passing (4 simulator + 3 bandit convergence), 6 skipped for later days

**Day 1 results (T=5000, 5 arms, weight=1.0):**

| Env | Bandit | Cum regret | Reward total |
|---|---|---|---|
| homogeneous | EpsilonGreedy(0.1) | 71.0 | 1167.6 |
| homogeneous | EpsilonGreedy(0.01) | 92.9 | 1145.6 |
| homogeneous | ThompsonSampling | **47.9** | **1190.7** |
| heterogeneous | EpsilonGreedy(0.1) | 274.5 | 1038.1 |
| heterogeneous | EpsilonGreedy(0.01) | 212.6 | 1100.0 |
| heterogeneous | ThompsonSampling | 250.9 | 1061.7 |

Note: in the heterogeneous env, ε-greedy(0.01) wins among the non-contextual baselines because once it commits to a high-overall-CTR arm it stops exploring — but it's still linear regret, just lower slope. Day 3 LinUCB should crush both.

Reward-total accounting: the "Reward total" column is summed **expected** reward (`sim.expected_reward(ctx, arm, w)`) — useful for noise-free seed comparison here. The Day-6 [results/summary.md](../results/summary.md) reports summed **realized** reward (`scalar_reward(sim.step(...))`), which is the noisier sample-path quantity used in the README's headline tables. Same env, two different summary metrics.

## Day 2 — LLM copy generation  ◐ reference impl committed; project reframed offline-first 2026-05-22
- [x] `CopyGenerator.generate_catalog` calls Claude with cached system prompt (2 cache_control blocks: SYSTEM_PERSONA + STYLE_CATALOG)
- [x] System prompt expanded to ~2700 tokens so it clears Sonnet 4.6's 2048-token min-cacheable-prefix
- [x] Cache stats surfaced on `gen.last_stats` (cache_creation/read tokens, hit_rate property)
- [x] `scripts/02_llm_quality_check.py` runs 4 briefs × 5 styles → 20 variants, logs per-call + aggregate hit rate, saves to `results/catalog.json`
- [x] **Decision (2026-05-22):** dropping live API entirely. The only Claude-compatible key reachable from this environment is an internal proxy that disallows this use case, and a personal Anthropic key is out of scope for the sprint. Generator code stays as a committed reference implementation (prompt caching + structured output via `messages.parse`); the catalog will be hand-curated for downstream days. README pitch shifts to "contextual bandit demo with Claude-ready integration code" instead of "Claude-powered". Annotate `scripts/02_llm_quality_check.py` as live-only reference; Day 5 `LLMJudge` likewise becomes a rule-based judge.

## Day 3 — LinUCB + multi-objective reward  ✓ done 2026-05-21
- [x] `LinUCB.select` / `update` implemented (disjoint per-arm A_inv, Sherman-Morrison rank-1 update; raises on missing context)
- [x] `scripts/03_linucb_pareto.py`: Pareto sweep over `w` in {0.0, 0.25, 0.5, 0.75, 1.0} on heterogeneous env; plot at `results/pareto_sweep.png`, csv at `results/pareto_sweep.csv`
- [x] `test_bandits.py::test_linucb_beats_thompson_on_contextual_env` passing (also added `test_linucb_requires_context`); 9 passed, 5 skipped
- [x] Tests: 9 passing total (was 7), 5 skipped for Days 4-5

**Day 3 results (T=5000, 4 user types, 5 arms — heterogeneous env):**

| w | EpsGreedy(0.1) scalar | Thompson scalar | LinUCB scalar | Oracle scalar |
|---|---|---|---|---|
| 0.00 | 0.7649 | 0.7656 | **0.8036** | 0.8135 |
| 0.25 | 0.5960 | 0.5904 | **0.6415** | 0.6520 |
| 0.50 | 0.4417 | 0.4377 | **0.4912** | 0.5092 |
| 0.75 | 0.3211 | 0.3165 | **0.3530** | 0.3710 |
| 1.00 | 0.2076 | 0.2123 | **0.2371** | 0.2625 |

LinUCB dominates both non-contextual baselines at every w. Gap to oracle is small at retention-heavy weights and grows at CTR-heavy weights — expected since CTR has more variance per arm/user-type so the linear model needs more data to converge.

## Day 4 — Offline policy evaluation  ✓ done 2026-05-22
- [x] `eval/offline.py`: `collect_logs`, `ips_estimate`, `snips_estimate`, `dr_estimate`, `true_value`. Deterministic-target framing (`target_action` + `target_propensity`); supports any policy whose action distribution is computable from the log entry.
- [x] `test_offline_estimators.py` un-skipped, all 3 passing: IPS within abs 0.03 of ground truth (T=3000); SNIPS variance < IPS variance over 20 seeds; DR MSE < IPS MSE with a "decent" reward model (true + N(0, 0.05) noise) over 20 seeds.
- [x] `scripts/04_offline_policy_eval.py`: 30-seed sweep, residual box+scatter plot, CSV at `results/offline_eval.csv`.
- [x] Tests: **12 passing total** (was 9), 2 skipped (Day 5 LLM-judge → repurposing as rule-based auditor).

**Day 4 results (n_seeds=30, T=3000, eps=0.3, target=oracle, w=1.0, mean V_true ≈ 0.252):**

| Estimator | mean residual | RMSE | std |
|---|---|---|---|
| IPS | -0.0065 | 0.0271 | 0.0268 |
| SNIPS | -0.0037 | 0.0213 | 0.0214 |
| DR | **-0.0034** | **0.0203** | **0.0204** |

Textbook ordering holds: IPS unbiased-but-high-variance, SNIPS lower variance via self-normalization, DR lowest RMSE thanks to the reward-model anchor. Practically, this means a hiring manager looking at the bandit zoo can answer "before we ship LinUCB, what would its CTR have been on last week's logs?" without redeploying — the right question for a Monetization team.

## Day 5 — Rule-based copy auditor + monitoring  ✓ done 2026-05-22  (was: LLM-as-judge)
- [x] Hand-curated `results/catalog.json`: 4 briefs × 5 styles = 20 entries, 13 real + 7 honestly-empty (e.g. discount empty when the brief has no promo, urgency empty when the brief has no deadline). All non-empty variants follow the rules in `prompts.py` (8-14 word headlines, 18-40 word bodies, second-person, no emoji/markdown, no fabricated facts).
- [x] `eval/copy_auditor.py`: rule-based `AuditScore` (clarity 1-5, on_brand 1-5, manipulativeness 1-5 LOWER better) with rationale strings. Empty variants → None (honest skip). Detects: word-count violations, missing second-person, generic filler, emoji, markdown/HTML, FOMO/guilt patterns, fake/vague scarcity, clickbait shapes, hard promises. Same interface the LLM judge would have had — drop-in replacement later.
- [x] `tests/test_copy_auditor.py`: 12 tests passing. Golden: clean variant scores 5/5/1; empty returns None; whole curated catalog scores ≥4 on clarity+on_brand and ≤2 on manipulativeness. Adversarial: FOMO+guilt+scarcity copy lands ≥4 manip; clickbait ≥3; hard promises ≥2; missing second-person, generic filler, and emoji each drop on_brand to ≤3; word-count violation and 4-sentence body each drop clarity; markdown drops both.
- [x] Catalog audit caught two real brand-voice misses in my first draft (arm 12 and arm 19 had no second-person) — fixed in `results/catalog.json`. This is exactly the failure mode the auditor exists to catch.
- [x] `monitoring/dashboard.py`: Streamlit + Altair, four panels (arm-pull share over time, cumulative regret vs oracle, per-arm reward boxplot, auditor-score heatmap) plus a curated-catalog inspection table. Live re-runs on every sidebar change (T, ε, α, weight, seed, bandits selected). Helpers smoke-tested headlessly.
- [x] Tests: **24 passing total** (was 12). 0 skipped — Day 5's two skipped LLM-judge tests were replaced by the 12-test auditor suite.

**Day 5 results:**

| Variant | clarity | on_brand | manipulativeness |
|---|---|---|---|
| arm 0 (urgency, real deadline)         | 5 | 5 | 1 |
| arm 1 (social_proof, real aggregate)   | 5 | 5 | 1 |
| arm 16 (social_proof, real cohort)     | 5 | 5 | 1 |
| Adversarial: "Last chance — your streak misses you tonight" | 4 | 5 | 5 |
| Adversarial: "You won't believe what we just added" | 5 | 4 | 3 |
| Adversarial: "Get fluent in three weeks, guaranteed to" | 5 | 5 | 2 |

The auditor is doing its job: clean copy at the top of the rubric, exactly the dark-pattern shapes the brand voice doc bans get flagged. Production payoff: drop a real LLM-judge in behind the same `CopyAuditor.score` interface and the dashboard panel keeps working.

## Day 6 — full ablation + results  ✓ done 2026-05-22
- [x] `scripts/run_full_eval.py` orchestrator: runs the 4-bandit zoo on the heterogeneous env (same seed for all → policy-only differences), reads cached `pareto_sweep.csv` and `offline_eval.csv` from Days 3-4, runs the rule-based auditor over `results/catalog.json`. Emits `results/summary.md` and `results/full_eval.csv`.
- [x] **NeuralBandit landed** (stretch goal): numpy-only shared-trunk MLP (input = concat(x, one_hot(arm))), online MSE, ε-greedy exploration. First attempt was per-arm MLPs which starved each head of data — switched to shared trunk so every step trains the network.
- [x] Honest scope on NeuralBandit: convergence test pinned to retention reward (w=0) where it beats ε-greedy by 26%; on raw Bernoulli CTR (w=1) at T=5000 the online MSE objective is too noisy and it underperforms ε-greedy. Documented in `neural.py` docstring and the README results section. Production fix would be log-loss on Bernoulli arms + replay buffer; out of scope for the sprint.
- [x] README rewrite: status now "end of Day 6", four populated results tables (bandit zoo, Pareto sweep, offline eval, auditor), running-it section with the actual scripts, framing now "contextual bandit demo with Claude-ready integration code" instead of "Claude-powered". Acknowledges the LLM is a reference impl, not a live dependency.
- [x] Cleanup: deleted stale `scripts/03_offline_policy_eval.py` stub (the real implementation is `scripts/04_offline_policy_eval.py`).
- [x] Tests: **26 passing total** (was 24). Added `test_neural_bandit_beats_eps_greedy_on_retention_reward` and `test_neural_bandit_requires_context`.

**Day 6 results (T=5000, weight=1.0, seed=0, heterogeneous env):**

| Algorithm | Cum regret | Achieved scalar reward |
|---|---:|---:|
| EpsilonGreedy(0.1) | 274.51 | 990.00 |
| ThompsonSampling | 250.88 | 998.00 |
| **LinUCB(α=1.0)** | **127.30** | **1132.00** |
| NeuralBandit(h=32) | 401.59 | 867.00 |

LinUCB cuts regret 49% vs Thompson and 54% vs ε-greedy by exploiting per-user-type structure. NeuralBandit's underperformance on noisy Bernoulli CTR is recorded honestly rather than papered over — the project has more credibility for showing the algorithm where it works and naming where it doesn't.

## Day 7 — README polish + blog
- [x] README results table fully populated (done end of Day 6 alongside `run_full_eval.py`)
- [ ] `docs/BLOG.md` first draft complete (~1500 words)
- [ ] Repo public on GitHub, pinned
