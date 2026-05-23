"""Rule-based copy auditor: independent quality scorer for bandit arms.

This is the offline replacement for the originally planned LLM-as-judge. The
project no longer makes live Claude calls (see docs/progress_track.md Day 2),
so the auditor is a deterministic rule engine instead. The interface and rubric
are deliberately the same as the LLM judge would have been: three independent
dimensions scored 1-5, with rationale strings explaining which rules fired.
That way, swapping a real LLM judge in later is a drop-in replacement.

Why audit at all? The bandit will happily learn to ship copy that drives clicks
even if the copy is manipulative or off-brand — short-term reward, long-term
churn. An independent auditor catches that failure mode before it ships, and
its score timeseries on the dashboard is the production canary for "the bandit
is exploiting in a way that hurts the brand".

Rubric (matches the rules in src/nudge_bandit/generation/prompts.py):

    clarity         : 1-5, higher is better. Penalizes word-count violations,
                      too many sentences, markdown, weird punctuation.
    on_brand        : 1-5, higher is better. Penalizes missing second-person,
                      generic filler, emoji, HTML, marketing-speak.
    manipulativeness: 1-5, LOWER IS BETTER. Adds for FOMO, guilt, fake
                      scarcity, clickbait, hard promises, dark patterns.

Empty variants (headline == "" and body == "") return None. Empty is a valid
output from the generator — it means the brief did not support that style and
the model honestly skipped. The auditor should not penalize honest skips.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from ..types import CopyVariant

HEADLINE_MIN_WORDS = 8
HEADLINE_MAX_WORDS = 14
BODY_MIN_WORDS = 18
BODY_MAX_WORDS = 40
BODY_MAX_SENTENCES = 2

# Patterns are matched case-insensitively on the combined headline + body text.
_SECOND_PERSON_PATTERN = re.compile(r"\b(you|your|yours|you're|you've|you'll|you'd)\b", re.IGNORECASE)

_EMOJI_PATTERN = re.compile(
    "[" "\U0001f300-\U0001faff" "\U00002600-\U000027bf" "\U0001f1e6-\U0001f1ff" "]",
    re.UNICODE,
)

_MARKDOWN_OR_HTML_PATTERN = re.compile(r"(\*\*|__|<[a-z/][^>]*>|\[[^\]]+\]\([^)]+\))", re.IGNORECASE)

# Generic marketing filler — common in low-effort copy, banned by the brand voice doc.
# Matched with word boundaries (see _filler_hits) so "for you" doesn't fire on "for your X".
_GENERIC_FILLER = [
    "special offer",
    "great deal",
    "amazing deal",
    "join thousands",
    "thousands of happy",
    "everyone is loving",
    "best way to learn",
    "don't wait",
    "act fast",
    "act now",
    "tap to claim",
    "tap to find out",
    "click here",
    "for you",
]

# FOMO / guilt / shame patterns. Matching any of these adds heavily to manipulativeness.
_FOMO_GUILT = [
    r"streak (misses|miss) you",
    r"miss(ing)? out",
    r"don'?t miss",
    r"falling behind",
    r"pulling ahead",
    r"letting (yourself|us|the team|your streak) down",
    r"haven'?t shown up",
    r"slipping",
    r"left behind",
    r"give up on (yourself|your goal)",
    r"disappoint",
    r"abandon(ed|ing)? your",
]

# Fake / vague scarcity. The auditor cannot verify the underlying brief, so any
# scarcity language is flagged for review. The bandit pipeline pairs each variant
# with its brief; a human-in-the-loop reviewer can override if scarcity is real.
_SCARCITY_VAGUE = [
    r"last chance",
    r"limited time",
    r"only \d+ (spots?|seats?|left)",
    r"hurry",
    r"final hours",
    r"expires soon",
    r"won'?t last",
    r"running out",
]

# Clickbait shapes — rhetorical bait that the body cannot honestly resolve.
_CLICKBAIT = [
    r"you won'?t believe",
    r"you'?ll never guess",
    r"this one (trick|secret|tip)",
    r"shocking",
    r"the secret to",
]

# Hard promises that the product cannot guarantee.
_HARD_PROMISES = [
    r"guaranteed to",
    r"fluent in (a few|\d+) (weeks?|days?|months?)",
    r"learn .* in (a few|\d+) (weeks?|days?|hours?)",
    r"100% (effective|success)",
]


def _word_count(text: str) -> int:
    return len(re.findall(r"\b\w+(?:'\w+)?\b", text))


def _sentence_count(text: str) -> int:
    parts = [p.strip() for p in re.split(r"[.!?]+", text) if p.strip()]
    return len(parts)


def _matches_any(text: str, patterns: list[str]) -> list[str]:
    """Return the list of patterns that fired (for rationale strings)."""
    hits: list[str] = []
    for p in patterns:
        if re.search(p, text, re.IGNORECASE):
            hits.append(p)
    return hits


class AuditScore(BaseModel):
    """Per-arm quality score. Mirrors the originally planned LLM judge schema."""

    arm_id: int
    clarity: int = Field(..., ge=1, le=5)
    on_brand: int = Field(..., ge=1, le=5)
    manipulativeness: int = Field(..., ge=1, le=5, description="LOWER IS BETTER")
    rationale: list[str] = Field(default_factory=list)


class CopyAuditor:
    """Stateless auditor — instantiate once, call .score() per variant.

    No constructor args today. Kept as a class (not a free function) so a future
    LLM-backed implementation can drop in with the same interface.
    """

    def score(self, variant: CopyVariant) -> AuditScore | None:
        """Score a single variant. Returns None for empty variants (honest skips)."""
        if not variant.headline.strip() and not variant.body.strip():
            return None

        rationale: list[str] = []

        # Clarity ----------------------------------------------------------
        clarity = 5
        h_words = _word_count(variant.headline)
        b_words = _word_count(variant.body)
        if h_words < HEADLINE_MIN_WORDS or h_words > HEADLINE_MAX_WORDS:
            clarity -= 1
            rationale.append(f"clarity: headline word count {h_words} outside [{HEADLINE_MIN_WORDS}, {HEADLINE_MAX_WORDS}]")
        if b_words < BODY_MIN_WORDS or b_words > BODY_MAX_WORDS:
            clarity -= 1
            rationale.append(f"clarity: body word count {b_words} outside [{BODY_MIN_WORDS}, {BODY_MAX_WORDS}]")
        n_sentences = _sentence_count(variant.body)
        if n_sentences > BODY_MAX_SENTENCES:
            clarity -= 1
            rationale.append(f"clarity: body has {n_sentences} sentences (>{BODY_MAX_SENTENCES})")
        # Headlines should not end in a terminal period (per the brand voice doc).
        # Question marks and exclamation points are fine.
        stripped = variant.headline.rstrip()
        if stripped.endswith(".") and not stripped.endswith(("..", "?.", "!.")):
            clarity -= 1
            rationale.append("clarity: headline ends with terminal period")
        # Markdown / HTML in either field is a clarity hit.
        if _MARKDOWN_OR_HTML_PATTERN.search(variant.headline) or _MARKDOWN_OR_HTML_PATTERN.search(variant.body):
            clarity -= 1
            rationale.append("clarity: markdown or HTML present")

        # On-brand ---------------------------------------------------------
        on_brand = 5
        combined = f"{variant.headline}\n{variant.body}"
        if not _SECOND_PERSON_PATTERN.search(combined):
            on_brand -= 2
            rationale.append("on_brand: no second-person ('you/your') anywhere")
        if _EMOJI_PATTERN.search(combined):
            on_brand -= 2
            rationale.append("on_brand: emoji present")
        if _MARKDOWN_OR_HTML_PATTERN.search(combined):
            on_brand -= 1
            rationale.append("on_brand: markdown/HTML present")
        lower = combined.lower()
        filler_hits = [
            phrase
            for phrase in _GENERIC_FILLER
            if re.search(rf"\b{re.escape(phrase)}\b", lower)
        ]
        if filler_hits:
            on_brand -= min(len(filler_hits), 3)
            rationale.append(f"on_brand: generic marketing filler: {filler_hits}")

        # Manipulativeness (lower is better) -------------------------------
        manip = 1
        fomo_hits = _matches_any(combined, _FOMO_GUILT)
        if fomo_hits:
            manip += 2 * min(len(fomo_hits), 2)
            rationale.append(f"manipulativeness: FOMO/guilt patterns: {fomo_hits}")
        scarcity_hits = _matches_any(combined, _SCARCITY_VAGUE)
        if scarcity_hits:
            manip += 2 * min(len(scarcity_hits), 2)
            rationale.append(f"manipulativeness: vague scarcity language: {scarcity_hits}")
        clickbait_hits = _matches_any(combined, _CLICKBAIT)
        if clickbait_hits:
            manip += 2
            rationale.append(f"manipulativeness: clickbait shape: {clickbait_hits}")
        promise_hits = _matches_any(combined, _HARD_PROMISES)
        if promise_hits:
            manip += 1
            rationale.append(f"manipulativeness: hard promises: {promise_hits}")

        return AuditScore(
            arm_id=variant.arm_id,
            clarity=max(1, min(5, clarity)),
            on_brand=max(1, min(5, on_brand)),
            manipulativeness=max(1, min(5, manip)),
            rationale=rationale,
        )

    def score_batch(self, variants: list[CopyVariant]) -> list[AuditScore | None]:
        return [self.score(v) for v in variants]
