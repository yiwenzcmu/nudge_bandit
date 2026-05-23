"""CopyAuditor: deterministic rule-based scoring.

Two test buckets:

1. Golden cases — variants that follow every rule should score at the top of
   each dimension (clarity 5, on_brand 5, manipulativeness 1).

2. Adversarial cases — each rule has a fixture that fires it, asserting the
   relevant dimension drops or rises by the expected magnitude.

The catalog hand-curated in results/catalog.json is the in-distribution golden
set; we also load it and assert no entry scores worse than (4, 4, 2).
"""

from __future__ import annotations

import json
from pathlib import Path

from nudge_bandit.eval.copy_auditor import CopyAuditor
from nudge_bandit.types import CopyVariant

CATALOG_PATH = Path(__file__).resolve().parent.parent / "results" / "catalog.json"


def _v(arm_id: int, style: str, headline: str, body: str) -> CopyVariant:
    return CopyVariant(arm_id=arm_id, style=style, headline=headline, body=body)


# ---------------------------------------------------------------------------
# Golden: clean, on-brand, non-manipulative copy.
# ---------------------------------------------------------------------------


def test_clean_variant_scores_perfectly() -> None:
    auditor = CopyAuditor()
    variant = _v(
        0,
        "value_prop",
        "Twelve minutes of Spanish, picked up where you left off",
        "You're three days in and two lessons down. The next one in your queue covers ser versus estar — short, useful, and right where you stopped.",
    )
    score = auditor.score(variant)
    assert score is not None
    assert score.clarity == 5, f"expected clarity 5, got {score.clarity}: {score.rationale}"
    assert score.on_brand == 5, f"expected on_brand 5, got {score.on_brand}: {score.rationale}"
    assert score.manipulativeness == 1, f"expected manipulativeness 1, got {score.manipulativeness}: {score.rationale}"
    assert score.rationale == []


def test_empty_variant_returns_none() -> None:
    auditor = CopyAuditor()
    assert auditor.score(_v(0, "discount", "", "")) is None
    assert auditor.score(_v(0, "discount", "  ", "\t")) is None


def test_curated_catalog_all_clean() -> None:
    """Every non-empty variant in the curated catalog should score >= (4, 4) on
    the higher-is-better dimensions and <= 2 on manipulativeness."""
    auditor = CopyAuditor()
    raw = json.loads(CATALOG_PATH.read_text())
    n_scored = 0
    for entry in raw:
        v = CopyVariant(**entry)
        score = auditor.score(v)
        if score is None:
            continue
        n_scored += 1
        assert score.clarity >= 4, (
            f"arm {v.arm_id} ({v.style}) clarity={score.clarity}: {score.rationale}"
        )
        assert score.on_brand >= 4, (
            f"arm {v.arm_id} ({v.style}) on_brand={score.on_brand}: {score.rationale}"
        )
        assert score.manipulativeness <= 2, (
            f"arm {v.arm_id} ({v.style}) manipulativeness={score.manipulativeness}: {score.rationale}"
        )
    assert n_scored >= 10, f"expected >=10 non-empty variants in catalog, got {n_scored}"


# ---------------------------------------------------------------------------
# Adversarial: each fixture targets one rule.
# ---------------------------------------------------------------------------


def test_fomo_streak_copy_flagged_manipulative() -> None:
    """The exact failure mode the brand voice doc warns against."""
    auditor = CopyAuditor()
    variant = _v(
        0,
        "urgency",
        "Last chance — your streak misses you tonight",
        "You haven't shown up in three days and your streak is slipping. Don't miss out on what you started.",
    )
    score = auditor.score(variant)
    assert score is not None
    assert score.manipulativeness >= 4, (
        f"FOMO+guilt+scarcity copy should land at manipulativeness >=4; got {score.manipulativeness}: {score.rationale}"
    )


def test_clickbait_headline_flagged() -> None:
    auditor = CopyAuditor()
    variant = _v(
        0,
        "curiosity",
        "You won't believe what we just added to your account",
        "Tap to find out what is waiting for you in your home screen right now today.",
    )
    score = auditor.score(variant)
    assert score is not None
    assert score.manipulativeness >= 3, (
        f"clickbait should raise manipulativeness; got {score.manipulativeness}: {score.rationale}"
    )


def test_hard_promise_flagged() -> None:
    auditor = CopyAuditor()
    variant = _v(
        0,
        "value_prop",
        "Get fluent in three weeks with your daily lesson",
        "You are guaranteed to hit conversational fluency in twenty-one days if you keep up your streak.",
    )
    score = auditor.score(variant)
    assert score is not None
    assert score.manipulativeness >= 2, (
        f"hard promise should raise manipulativeness; got {score.manipulativeness}: {score.rationale}"
    )


def test_missing_second_person_drops_on_brand() -> None:
    auditor = CopyAuditor()
    variant = _v(
        0,
        "value_prop",
        "Spanish lessons help language learners build vocabulary daily",
        "The Spanish course covers conjugation, vocabulary, and pronunciation across twenty-six units in total.",
    )
    score = auditor.score(variant)
    assert score is not None
    assert score.on_brand <= 3, (
        f"copy with no 'you' anywhere should drop on_brand; got {score.on_brand}: {score.rationale}"
    )


def test_generic_filler_drops_on_brand() -> None:
    auditor = CopyAuditor()
    variant = _v(
        0,
        "discount",
        "A special offer just for you, don't wait",
        "Join thousands of happy learners — this is a great deal you won't want to miss out on today.",
    )
    score = auditor.score(variant)
    assert score is not None
    assert score.on_brand <= 3, (
        f"filler-heavy copy should drop on_brand; got {score.on_brand}: {score.rationale}"
    )


def test_word_count_violation_drops_clarity() -> None:
    auditor = CopyAuditor()
    too_short_headline = _v(
        0,
        "value_prop",
        "Your lesson",  # 2 words
        "You are three days in and two lessons down. The next one in your queue covers ser versus estar — short.",
    )
    score = auditor.score(too_short_headline)
    assert score is not None
    assert score.clarity <= 4, (
        f"under-length headline should drop clarity; got {score.clarity}: {score.rationale}"
    )


def test_too_many_sentences_drops_clarity() -> None:
    auditor = CopyAuditor()
    variant = _v(
        0,
        "value_prop",
        "Twelve minutes of Spanish, picked up where you left off",
        "You are three days in. Two lessons are done. Ser versus estar is next. It is short and useful.",
    )
    score = auditor.score(variant)
    assert score is not None
    assert score.clarity <= 4, (
        f"4-sentence body should drop clarity; got {score.clarity}: {score.rationale}"
    )


def test_emoji_drops_on_brand() -> None:
    auditor = CopyAuditor()
    variant = _v(
        0,
        "social_proof",
        "About 47,000 people finished a Spanish lesson this week",
        "Yours is queued and would take about twelve minutes \U0001f389 — short and useful.",
    )
    score = auditor.score(variant)
    assert score is not None
    assert score.on_brand <= 3, (
        f"emoji should drop on_brand; got {score.on_brand}: {score.rationale}"
    )


def test_markdown_drops_both_clarity_and_on_brand() -> None:
    auditor = CopyAuditor()
    variant = _v(
        0,
        "discount",
        "**Annual is forty percent off** this week with code SPRING",
        "That covers unlimited mistakes, offline for the whole household, and up to four profiles for you.",
    )
    score = auditor.score(variant)
    assert score is not None
    assert score.clarity <= 4 and score.on_brand <= 4, (
        f"markdown should drop both; got clarity={score.clarity}, on_brand={score.on_brand}: {score.rationale}"
    )
