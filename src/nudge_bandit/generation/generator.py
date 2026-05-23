"""CopyGenerator: Claude-backed batched variant generation with prompt caching.

The system prompt (SYSTEM_PERSONA + STYLE_CATALOG) is identical across every
brief in a run, so both blocks are marked with cache_control. After the first
call the prefix is served from cache; we surface that on
`response.usage.cache_read_input_tokens` and expose it via `last_stats`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from anthropic import Anthropic
from pydantic import BaseModel, Field

from ..types import COPY_STYLES, CopyStyle, CopyVariant
from .prompts import STYLE_CATALOG, SYSTEM_PERSONA, user_message

log = logging.getLogger(__name__)


SCHEMA_HINT = """{
  "variants": [
    {"style": "<one of the requested styles>", "headline": "...", "body": "..."}
  ]
}"""


class _LLMVariant(BaseModel):
    """Shape the LLM returns per variant. arm_id is assigned post-hoc by the caller."""

    style: CopyStyle
    headline: str = Field(..., description="8-14 word notification headline, plain text")
    body: str = Field(..., description="1-2 sentence body, 18-40 words")


class _CatalogResponse(BaseModel):
    variants: list[_LLMVariant]


@dataclass
class CacheStats:
    """Cache accounting from one messages.parse call."""

    input_tokens: int
    output_tokens: int
    cache_creation_tokens: int
    cache_read_tokens: int

    @property
    def cached_prefix_tokens(self) -> int:
        return self.cache_creation_tokens + self.cache_read_tokens

    @property
    def hit_rate(self) -> float:
        """Fraction of cacheable-prefix tokens served from cache on this call.

        Undefined (returns 0.0) when no cacheable prefix was sent — e.g., the
        prefix was below the model's minimum cacheable size and the API
        silently skipped caching.
        """
        denom = self.cached_prefix_tokens
        if denom == 0:
            return 0.0
        return self.cache_read_tokens / denom


class CopyGenerator:
    """Claude-backed copy variant generator with a cached system prompt.

    Usage:
        gen = CopyGenerator(model="claude-sonnet-4-6", api_key=cfg.anthropic_api_key)
        variants = gen.generate_catalog(brief="...", styles=["urgency", "discount"])
        print(gen.last_stats.hit_rate)
    """

    def __init__(self, model: str, api_key: str, starting_arm_id: int = 0) -> None:
        self.model = model
        self._client = Anthropic(api_key=api_key)
        self._next_arm_id = starting_arm_id
        self.last_stats: CacheStats | None = None

    def generate_catalog(self, brief: str, styles: list[str]) -> list[CopyVariant]:
        """Generate one CopyVariant per requested style.

        Empty variants (LLM returned headline="" because the brief did not
        support the style) are preserved in the output so the caller can see
        which styles were skipped. Each returned variant gets a fresh arm_id.
        """
        for s in styles:
            if s not in COPY_STYLES:
                raise ValueError(f"unknown style {s!r}; allowed: {COPY_STYLES}")

        response = self._client.messages.parse(
            model=self.model,
            max_tokens=2048,
            system=[
                {
                    "type": "text",
                    "text": SYSTEM_PERSONA,
                    "cache_control": {"type": "ephemeral"},
                },
                {
                    "type": "text",
                    "text": STYLE_CATALOG,
                    "cache_control": {"type": "ephemeral"},
                },
            ],
            messages=[
                {
                    "role": "user",
                    "content": user_message(brief, styles, SCHEMA_HINT),
                },
            ],
            output_format=_CatalogResponse,
        )

        usage = response.usage
        self.last_stats = CacheStats(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_creation_tokens=usage.cache_creation_input_tokens or 0,
            cache_read_tokens=usage.cache_read_input_tokens or 0,
        )
        log.info(
            "generate_catalog brief=%r styles=%s cache_create=%d cache_read=%d in=%d out=%d",
            brief[:40],
            styles,
            self.last_stats.cache_creation_tokens,
            self.last_stats.cache_read_tokens,
            self.last_stats.input_tokens,
            self.last_stats.output_tokens,
        )

        parsed = self._extract_parsed(response)
        return self._assign_arm_ids(parsed.variants, styles)

    @staticmethod
    def _extract_parsed(response) -> _CatalogResponse:  # type: ignore[no-untyped-def]
        """Pull the parsed Pydantic object out of the first ParsedTextBlock.

        messages.parse returns a ParsedMessage whose content blocks may include
        ParsedTextBlock entries — each has a .parsed attribute holding the
        validated Pydantic instance. We take the first one.
        """
        for block in response.content:
            parsed = getattr(block, "parsed", None)
            if isinstance(parsed, _CatalogResponse):
                return parsed
        raise RuntimeError(
            f"messages.parse returned no _CatalogResponse block; content={response.content!r}"
        )

    def _assign_arm_ids(
        self, llm_variants: list[_LLMVariant], requested_styles: list[str]
    ) -> list[CopyVariant]:
        """Match LLM-returned variants back to the requested style order and assign arm_ids.

        The LLM is asked to return styles in order, but we still index by style
        so a reorder does not silently shuffle the catalog.
        """
        by_style: dict[str, _LLMVariant] = {v.style: v for v in llm_variants}
        out: list[CopyVariant] = []
        for style in requested_styles:
            v = by_style.get(style)
            if v is None:
                v = _LLMVariant(style=style, headline="", body="")
            out.append(
                CopyVariant(
                    arm_id=self._next_arm_id,
                    style=v.style,
                    headline=v.headline,
                    body=v.body,
                )
            )
            self._next_arm_id += 1
        return out
