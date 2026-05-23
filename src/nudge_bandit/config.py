"""Centralized config: env-var loading and model selection."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Config:
    anthropic_api_key: str
    model: str
    judge_model: str
    log_level: str


def load_config() -> Config:
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY not set. Copy .env.example to .env and fill it in."
        )
    return Config(
        anthropic_api_key=key,
        model=os.environ.get("NUDGE_MODEL", "claude-sonnet-4-6"),
        judge_model=os.environ.get("NUDGE_JUDGE_MODEL", "claude-sonnet-4-6"),
        log_level=os.environ.get("NUDGE_LOG_LEVEL", "INFO"),
    )


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
    )
