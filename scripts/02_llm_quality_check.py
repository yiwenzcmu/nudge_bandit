"""Day 2: seed the copy catalog by calling Claude on a handful of briefs.

For each brief we ask for one variant per style (5 styles), so 4 briefs produces
~20 variants. The system prompt is identical across briefs and is sent with
cache_control, so we expect the first call to populate the cache and subsequent
calls to read from it — the script prints the per-call hit rate plus an aggregate
at the end (Day 2 target: >70% on calls after the first).

Day 5 will extend this script to add an LLM-as-judge pass over the catalog.

Outputs:
- results/catalog.json    (list[CopyVariant] across all briefs)

Real Claude API calls; budget well under $1 with prompt caching on.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from nudge_bandit.config import load_config, setup_logging
from nudge_bandit.generation import CopyGenerator
from nudge_bandit.generation.generator import CacheStats
from nudge_bandit.types import COPY_STYLES

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

# Four briefs chosen to give each style a fair shot at producing a real variant
# (rather than the LLM returning an empty variant for everything). Each brief
# explicitly carries facts the style needs: a real deadline, a real aggregate,
# a real promo, a specific reader, a real lesson fact.
BRIEFS: list[dict[str, str]] = [
    {
        "name": "new_user_trial",
        "brief": (
            "Reader: new signup, day 3, has completed 2 Spanish lessons so far. "
            "Product fact: free trial ends in 6 hours. After it ends they keep "
            "their progress but lose access to grammar drills. "
            "Aggregate: 47,000 learners finished a Spanish lesson this week. "
            "Promo: none. "
            "Lesson fact: the next lesson in their queue is 'why Spanish has two "
            "verbs for to be (ser vs estar)' and takes about 12 minutes."
        ),
    },
    {
        "name": "lapsing_commuter",
        "brief": (
            "Reader: lapsing user, last active 11 days ago, historically did "
            "Spanish lessons on a morning subway commute. "
            "Product fact: offline mode is on by default; tunnel internet is "
            "not required. "
            "Aggregate: 23,500 learners reactivated this month after a similar "
            "lapse. "
            "Promo: none. "
            "Lesson fact: they were 60% through unit four (food and ordering) "
            "when they paused."
        ),
    },
    {
        "name": "annual_promo",
        "brief": (
            "Reader: casual user, 47 days since signup, has annual-considerer "
            "behavior (visited pricing page twice). "
            "Product fact: annual plan unlocks unlimited mistakes and offline "
            "for the whole household (up to 4 profiles). "
            "Aggregate: none. "
            "Promo: 40 percent off annual plan this week with code SPRING. "
            "Lesson fact: none specifically."
        ),
    },
    {
        "name": "power_streak",
        "brief": (
            "Reader: power user, 312-day streak, finishes ~3 lessons per day. "
            "Product fact: new advanced unit just shipped, 'business Spanish' — "
            "covers meetings, email, negotiation vocab. "
            "Aggregate: 8,900 power learners unlocked the new unit in its first "
            "48 hours. "
            "Promo: none. "
            "Lesson fact: the opening lesson teaches the conditional tense in "
            "negotiation contexts and takes about 9 minutes."
        ),
    },
]


def aggregate_hit_rate(per_call: list[CacheStats]) -> float:
    cached_prefix_total = sum(s.cached_prefix_tokens for s in per_call)
    if cached_prefix_total == 0:
        return 0.0
    read_total = sum(s.cache_read_tokens for s in per_call)
    return read_total / cached_prefix_total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=len(BRIEFS),
        help="Cap on number of briefs (default: run all 4)",
    )
    args = parser.parse_args()

    cfg = load_config()
    setup_logging(cfg.log_level)
    log = logging.getLogger("02_llm_quality_check")

    RESULTS_DIR.mkdir(exist_ok=True)

    gen = CopyGenerator(model=cfg.model, api_key=cfg.anthropic_api_key)
    styles = list(COPY_STYLES)

    catalog: list[dict] = []
    per_call_stats: list[CacheStats] = []

    briefs = BRIEFS[: args.limit]
    print(f"Generating {len(briefs)} briefs * {len(styles)} styles = {len(briefs) * len(styles)} variants")
    print(f"Model: {cfg.model}\n")

    for i, brief in enumerate(briefs):
        print(f"[{i + 1}/{len(briefs)}] {brief['name']}")
        variants = gen.generate_catalog(brief=brief["brief"], styles=styles)
        stats = gen.last_stats
        assert stats is not None  # generate_catalog always sets it
        per_call_stats.append(stats)

        non_empty = sum(1 for v in variants if v.headline.strip())
        print(
            f"  variants: {len(variants)} ({non_empty} non-empty)  "
            f"cache: create={stats.cache_creation_tokens} read={stats.cache_read_tokens}  "
            f"hit_rate={stats.hit_rate:.1%}"
        )

        for v in variants:
            catalog.append(
                {
                    "brief_name": brief["name"],
                    **v.model_dump(),
                }
            )

    out_path = RESULTS_DIR / "catalog.json"
    out_path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False))

    print("\nSummary")
    print("-------")
    print(f"Total variants: {len(catalog)}")
    print(f"Non-empty:      {sum(1 for v in catalog if v['headline'].strip())}")
    overall = aggregate_hit_rate(per_call_stats)
    print(f"Overall cache hit rate (across all calls): {overall:.1%}")
    if len(per_call_stats) > 1:
        after_first = aggregate_hit_rate(per_call_stats[1:])
        print(f"Cache hit rate after first call:           {after_first:.1%}  (Day 2 target: >70%)")
    print(f"\ncatalog -> {out_path}")


if __name__ == "__main__":
    main()
