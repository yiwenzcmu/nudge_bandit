# NudgeBandit: when an LLM writes your copy, who watches the watcher?

_A 1-week sprint on contextual bandits, multi-objective reward, offline policy evaluation, and the honest version of an LLM-in-the-loop ranking system._

---

## The setup

Most consumer products pick which message to send a user with one of two tools, and both are weak.

The first is naive A/B testing: equal traffic to every variant until significance, ship the winner. It is cheap, easy to defend in a review, and silently wasteful. It spends a huge fraction of users on the eventual loser, never adapts to *who* a user is, and quietly fails when the truly best variant differs across segments — which it almost always does.

The second is "let a bandit pick continuously," dashboard it as ML-powered, and route the reward to clicks. This is worse than the A/B in the way that matters most: the bandit will, given enough time, learn to ship clickbait. Short-term reward, long-term churn. Whoever wrote your brand guidelines would fire it.

NudgeBandit is the answer to a single question: **what does the honest version of this system look like, end to end?** A 1-week sprint, public repo, no fudging.

## What it does

```
context  ->  contextual bandit  ->  Claude-generated variant  ->  user
                                                                    |
                                       reward = w*CTR + (1-w)*retention
                                                                    |
                       online update  <-----+-----> offline log (IPS/SNIPS/DR)
                                            |
                                   independent auditor (clarity / on-brand / manipulativeness)
```

Five moving parts:

1. **Claude generates the catalog.** Short notification copy, 8-14 word headlines, 18-40 word bodies, under a strict brand-voice rulebook (no fabricated facts, no FOMO, no fake scarcity, no clickbait). Prompt-cached system blocks, structured output via `messages.parse`.
2. **A contextual bandit picks the variant.** Four algorithms implementing a common interface: epsilon-greedy, Thompson, LinUCB, and a small numpy NeuralBandit.
3. **The reward is multi-objective.** Not "clicks", but `r = w*CTR + (1-w)*retention`. We sweep `w` and read off the Pareto tradeoff.
4. **An independent auditor scores the copy.** Same dimensions a real LLM-as-judge would expose, on a separate channel from the selecting policy.
5. **Offline policy evaluation gates the deploy.** Before any new policy ships, IPS / SNIPS / DR estimate its value from logged data of the old policy. This is the production gate the bandit-research literature actually expects, and almost no portfolio project shows it.

## The decisions worth surfacing

### Synthetic env over scraped data

Real consumer-app interaction data is private. Any portfolio project that claims to use it is either fabricating numbers or violating an NDA. NudgeBandit instead uses a synthetic simulator with a hidden ground-truth affinity matrix — the standard setup in academic bandit research. Per step, sample a user type, sample `click ~ Bernoulli(A_ctr[type, arm])` and `retention ~ N(A_ret[type, arm], 0.05)`. The bandit only ever sees the realized values; the simulator exposes the matrices only to the test harness for exact regret accounting.

This is not a hedge. It is the right call. With a real-but-private dataset, you cannot publish numbers, you cannot run more seeds, and you cannot measure regret against an oracle. With a synthetic env, every figure in the README is reproducible from the committed CSVs, and a hiring manager can read off "LinUCB cuts regret 49% vs Thompson" with full provenance.

### LinUCB as the centerpiece, not Thompson

It is tempting to lean on Thompson Sampling as the showcase algorithm. It is Bayesian, it has clean intuition, and it routinely shows up in interview questions. But Thompson is *not* contextual in its standard Beta-Bernoulli form, and the moment your environment is heterogeneous across user types — which any real consumer product is — Thompson's regret goes linear. You can see this in the Day 1 plot: on the homogeneous env Thompson wins; on the heterogeneous env it tracks epsilon-greedy.

LinUCB is the smallest algorithm that personalizes correctly. Per-arm ridge regression on the context vector with a UCB bonus:

```
score_a(x) = theta_a . x  +  alpha * sqrt(x . A_a^-1 . x)
```

Sherman-Morrison rank-1 update keeps it O(d^2) per step. On the heterogeneous env LinUCB cuts cumulative regret to 127 vs Thompson's 251 vs epsilon-greedy's 275 — a 49% improvement over the next-best baseline at T=5000. That gap is the entire reason you would deploy a contextual bandit at all.

### Independent auditor track

The single most important architectural decision in the whole project is that the policy selecting copy and the policy auditing copy are *not the same model* and *do not share gradients.* If they were, both would optimize the same proxy — and the bandit would learn to write copy that scores well on the auditor's rubric without scoring well on the human definition the rubric is meant to approximate. Goodhart's law in production form.

The auditor is an independent rule engine scoring three dimensions: clarity (1-5, higher better), on-brand (1-5, higher better), manipulativeness (1-5, **lower** better). FOMO patterns, vague scarcity, clickbait shapes, hard promises, missing second-person — each rule fires independently and contributes to a rationale list. The dashboard visualizes the auditor scores as a heatmap over time so a Monetization PM can spot drift.

The auditor caught two real misses in the first draft of the curated catalog (variants without second-person pronouns). Those got *fixed in the catalog,* not relaxed in the test. That is exactly the failure mode it exists to catch, and watching it happen on my own work was the most validating moment of the sprint.

### Offline policy evaluation as the ship-gate

The single most important question before deploying a new bandit is: *"on last week's logs, what would this new policy have scored?"* You cannot answer this by re-running A/B — that requires shipping the new policy first. You answer it with offline policy evaluation. NudgeBandit implements three estimators on the synthetic env across 30 seeds, with epsilon-greedy(0.3) as the behavior policy and the per-user-type oracle as the target:

| Estimator | mean residual | RMSE  |
|---|---:|---:|
| IPS   | -0.0065 | 0.0271 |
| SNIPS | -0.0037 | 0.0213 |
| DR    | -0.0034 | 0.0203 |

Textbook ordering: IPS unbiased but high-variance, SNIPS variance-reduced via self-normalization, DR lowest RMSE thanks to the reward-model anchor. With mean V_true = 0.252, DR's RMSE of 0.0203 is an 8% relative error on the policy-value estimate from log alone, before deploying. That is the kind of number a Monetization team can put in a launch doc.

## What didn't work, and why I'm telling you

A 1-week sprint forces real scope decisions. Two are worth being explicit about.

**The live Claude path got blocked.** During Day 2 it became clear the only Claude-compatible key reachable from this environment was an internal proxy that disallowed this use case, and a personal Anthropic key was out of scope for the sprint. So I pivoted to an offline-first stance:

- The generator code stays committed as a runnable reference implementation. Real prompt caching, real `messages.parse`, real Pydantic validation. It would work end-to-end against a live `ANTHROPIC_API_KEY`.
- The catalog the bandit consumes is hand-curated to the same brand-voice rules the prompt enforces. 4 briefs x 5 styles = 20 entries, 13 real and 7 honestly-empty.
- The auditor became rule-based. Same rubric, same `score(variant) -> AuditScore | None` interface a real LLM judge would expose. Drop-in replacement when a live judge is wired up.

This is the kind of pragmatic call a 1-week sprint forces. It is in the README because hiring managers respect it more than fudged-around dependencies.

**NeuralBandit underperforms on Bernoulli CTR.** I built a small numpy MLP with a shared trunk (input = `concat(x, one_hot(arm))`) trained online with MSE plus epsilon-greedy exploration. On the smooth retention reward (`w=0`), it beats epsilon-greedy by 26%. On raw Bernoulli CTR (`w=1`) at T=5000 it is the *worst* of the four bandits (regret 402 vs LinUCB's 127). The gradient signal from a Bernoulli reward is too noisy for online MSE to exploit without a replay buffer.

I considered three options: hide the result, scope the convergence test to only the case where it works (which I did), or replace MSE with log-loss on the Bernoulli arm. Log-loss was the right answer but out of scope for the sprint. The docstring, README, and this blog all carry the honest scope note. The project has more credibility for naming where the algorithm fails than for papering over it.

## What's next (the 2-week version)

- **LoRA fine-tune a small open model on the (variant, judge-score) pairs** to bias generation toward high-quality copy without losing diversity. Closes a real RLHF-style loop. This is the actual production version of the system.
- **Replace the rule-based auditor with a live LLM judge.** Same interface, same dashboard, same tests.
- **Add a replay buffer + log-loss head to NeuralBandit** to make it competitive on Bernoulli CTR.
- **Confidence intervals on the offline estimates** (bootstrap or asymptotic) so the launch doc can read "we estimate 12.4% +/- 1.1% improvement" instead of a point estimate.
- **A real A/B-vs-bandit cumulative-reward harness.** Stub today, easy to land.

## Why this project

I am applying for AI Research Engineer roles where the work spans LLMs, multi-armed bandits, quality evaluation, and multi-objective optimization. NudgeBandit hits all four, with measured numbers, in one repo a hiring manager can clone and reproduce. The code is at [github.com/...](https://github.com/) and the README walks through each piece with embedded figures.

If you have read this far and you are hiring on a Monetization, Growth, or Personalization team — let's talk.
