"""Typed data structures for knowledge chunks, guardrails, metering, and responses."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

ActionType = Literal[
    "answer",
    "abstain",
    "refuse_off_topic",
    "refuse_unsafe",
    "refuse_injection",
    "refuse_budget",
]


@dataclass(frozen=True)
class KnowledgeChunk:
    """A single citable section from the policy knowledge base."""

    doc_id: str
    section_id: str
    doc_title: str
    title: str
    category: str
    version: str
    tags: tuple[str, ...]
    content: str

    @property
    def citation_label(self) -> str:
        return f"{self.doc_title} — {self.title}"

    def to_context_block(self) -> str:
        return f"[{self.section_id}] {self.title}\n{self.content}"


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved knowledge section paired with transparent relevance scores."""

    chunk: KnowledgeChunk
    score: float
    bm25_score: float
    cosine_score: float
    term_coverage: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "section_id": self.chunk.section_id,
            "doc_id": self.chunk.doc_id,
            "title": self.chunk.title,
            "doc_title": self.chunk.doc_title,
            "category": self.chunk.category,
            "score": round(self.score, 4),
            "bm25_score": round(self.bm25_score, 4),
            "cosine_score": round(self.cosine_score, 4),
            "term_coverage": round(self.term_coverage, 4),
            "excerpt": self.chunk.content,
        }


@dataclass(frozen=True)
class GuardrailDecision:
    """Result from input safety, injection, or remit guardrail checks."""

    allowed: bool
    stage: str
    action: ActionType
    reason: str
    risk_score: float
    triggered_rules: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "stage": self.stage,
            "action": self.action,
            "reason": self.reason,
            "risk_score": round(self.risk_score, 4),
            "triggered_rules": list(self.triggered_rules),
        }


@dataclass(frozen=True)
class StageUsage:
    """Token counts attributed to a single pipeline stage."""

    stage: str
    input_tokens: int
    output_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class UsageReport:
    """Complete token, cost, and model-comparison report for one turn."""

    model: str
    provider: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    cost_source: str  # "estimated_local" | "provider_reported"
    stages: list[StageUsage] = field(default_factory=list)
    model_cost_comparison_usd: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "provider": self.provider,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "estimated_cost_usd": round(self.estimated_cost_usd, 8),
            "cost_source": self.cost_source,
            "stages": [asdict(s) | {"total_tokens": s.total_tokens} for s in self.stages],
            "model_cost_comparison_usd": {
                k: round(v, 8) for k, v in self.model_cost_comparison_usd.items()
            },
        }


@dataclass
class AssistantResponse:
    """Full structured response returned by GroundedAssistant.ask()."""

    query: str
    answer: str
    action: ActionType
    grounded: bool
    citations: list[str]
    retrieved: list[RetrievedChunk]
    guardrail_trace: list[GuardrailDecision]
    usage: UsageReport
    latency_ms: float
    confidence: float
    warnings: list[str] = field(default_factory=list)
    session_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "answer": self.answer,
            "action": self.action,
            "grounded": self.grounded,
            "citations": list(self.citations),
            "retrieved": [r.to_dict() for r in self.retrieved],
            "guardrail_trace": [g.to_dict() for g in self.guardrail_trace],
            "usage": self.usage.to_dict(),
            "latency_ms": round(self.latency_ms, 2),
            "confidence": round(self.confidence, 4),
            "warnings": list(self.warnings),
            "session_id": self.session_id,
        }
