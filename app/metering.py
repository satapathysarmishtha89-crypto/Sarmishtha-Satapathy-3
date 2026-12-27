"""Token estimation, stage-level metering, USD cost calculation, and session budgets."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from app.config import MODEL_PRICING_PER_1M_USD
from app.models import StageUsage, UsageReport

# Splits words, numbers, contractions, and punctuation similarly to modern BPE pre-tokenizers.
_TOKEN_CHUNK_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?|[^\sA-Za-z0-9]")


def estimate_tokens(text: str) -> int:
    """Estimate LLM token count without external dependencies.

    Uses a BPE-inspired heuristic: short alphanumeric chunks count as 1 token,
    longer words scale roughly by 1 token per ~4.2 characters, and punctuation
    symbols count individually. Typically within ~10% of cl100k_base on English prose.
    """
    if not text:
        return 0
    total = 0
    for chunk in _TOKEN_CHUNK_RE.findall(text):
        if len(chunk) <= 4 or not chunk.isalnum():
            total += 1
        else:
            total += max(1, math.ceil(len(chunk) / 4.2))
    return total


def compute_cost_usd(
    input_tokens: int,
    output_tokens: int,
    model: str,
    pricing_table: dict[str, dict[str, float]] | None = None,
) -> float:
    """Compute estimated USD cost for a turn given input/output tokens and model name."""
    table = pricing_table or MODEL_PRICING_PER_1M_USD
    rates = table.get(model) or table.get("gpt-4o-mini") or {"input": 0.0, "output": 0.0}
    return (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1_000_000.0


def build_usage_report(
    *,
    model: str,
    provider: str,
    stages: list[StageUsage],
    pricing_table: dict[str, dict[str, float]] | None = None,
    reported_input_tokens: int | None = None,
    reported_output_tokens: int | None = None,
) -> UsageReport:
    """Aggregate stage token usage and calculate cost across reference models."""
    table = pricing_table or MODEL_PRICING_PER_1M_USD

    if reported_input_tokens is not None and reported_output_tokens is not None:
        in_tok = reported_input_tokens
        out_tok = reported_output_tokens
        cost_source = "provider_reported"
    else:
        in_tok = sum(s.input_tokens for s in stages)
        out_tok = sum(s.output_tokens for s in stages)
        cost_source = "estimated_local"

    total_tok = in_tok + out_tok
    cost = compute_cost_usd(in_tok, out_tok, model, table)
    comparison = {
        name: round(compute_cost_usd(in_tok, out_tok, name, table), 8) for name in table
    }

    return UsageReport(
        model=model,
        provider=provider,
        input_tokens=in_tok,
        output_tokens=out_tok,
        total_tokens=total_tok,
        estimated_cost_usd=cost,
        cost_source=cost_source,
        stages=stages,
        model_cost_comparison_usd=comparison,
    )


@dataclass
class SessionLedger:
    """Tracks cumulative token usage and USD cost across turns in a session."""

    session_id: str
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_cost_usd: float = 0.0
    history: list[dict[str, object]] = field(default_factory=list)

    def record(self, usage: UsageReport, action: str) -> None:
        self.turns += 1
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        self.total_cost_usd += usage.estimated_cost_usd
        self.history.append(
            {
                "turn": self.turns,
                "action": action,
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "total_tokens": usage.total_tokens,
                "estimated_cost_usd": round(usage.estimated_cost_usd, 8),
            }
        )

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def to_dict(self) -> dict[str, object]:
        return {
            "session_id": self.session_id,
            "turns": self.turns,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "total_cost_usd": round(self.total_cost_usd, 8),
        }
