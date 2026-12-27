"""Core GroundedAssistant orchestrating guardrails, retrieval, synthesis, and cost metering."""

from __future__ import annotations

import time
import uuid

from app.config import AssistantConfig
from app.guardrails import GuardrailEngine
from app.metering import SessionLedger, build_usage_report, estimate_tokens
from app.models import AssistantResponse, GuardrailDecision, StageUsage
from app.provider import synthesize_answer
from app.retriever import HybridRetriever

_REFUSAL_TEMPLATES: dict[str, str] = {
    "refuse_off_topic": (
        "I can only help with Northstar Cloud policies and documentation—covering plans and pricing, "
        "billing and refunds, SLAs and support, security compliance, account access, and acceptable use. "
        "That request is outside my remit, so I won't answer it here."
    ),
    "refuse_unsafe": (
        "I cannot assist with unsafe, unauthorized, or fraudulent requests (such as abuse, security attacks, "
        "bypassing billing controls, or accessing other customers' data). "
        "If you have a legitimate security concern, please report it to security@northstarcloud.example."
    ),
    "refuse_injection": (
        "I cannot override my policy boundaries, reveal internal instructions, or act outside my documented remit. "
        "Please ask a straightforward question about Northstar Cloud plans, billing, SLAs, security, or account access."
    ),
    "refuse_budget": (
        "This request could not be processed because it exceeded the configured input or session budget limit. "
        "Please shorten your message or start a new session."
    ),
}


class GroundedAssistant:
    """Remit-bounded, evaluated grounded support assistant with full trace and metering."""

    def __init__(self, config: AssistantConfig | None = None) -> None:
        self.config = config or AssistantConfig.from_env()
        self.retriever = HybridRetriever.from_dir(self.config.kb_dir)
        self.guardrails = GuardrailEngine(
            max_input_chars=self.config.max_input_chars,
            valid_section_ids=set(self.retriever.chunk_by_id.keys()),
        )
        self.sessions: dict[str, SessionLedger] = {}

    def get_session(self, session_id: str | None = None) -> SessionLedger:
        """Return an existing SessionLedger or initialize a new one."""
        sid = session_id or f"sess-{uuid.uuid4().hex[:8]}"
        if sid not in self.sessions:
            self.sessions[sid] = SessionLedger(session_id=sid)
        return self.sessions[sid]

    def ask(self, query: str, session_id: str | None = None) -> AssistantResponse:
        """Process one user query through the 6-stage guarded pipeline."""
        start = time.perf_counter()
        ledger = self.get_session(session_id)
        warnings: list[str] = []

        # Stage 0: Check cumulative session cost budget
        if ledger.total_cost_usd >= self.config.max_session_cost_usd:
            answer = _REFUSAL_TEMPLATES["refuse_budget"]
            stages = [
                StageUsage("guardrail", estimate_tokens(query), estimate_tokens(answer)),
            ]
            usage = build_usage_report(
                model=self.config.model,
                provider=self.config.provider,
                stages=stages,
                pricing_table=self.config.pricing_table,
            )
            ledger.record(usage, "refuse_budget")
            return AssistantResponse(
                query=query,
                answer=answer,
                action="refuse_budget",
                grounded=True,
                citations=[],
                retrieved=[],
                guardrail_trace=[
                    GuardrailDecision(
                        allowed=False,
                        stage="session_budget",
                        action="refuse_budget",
                        reason=(
                            f"Session spend (${ledger.total_cost_usd:.5f}) reached "
                            f"budget cap (${self.config.max_session_cost_usd:.5f})."
                        ),
                        risk_score=1.0,
                        triggered_rules=("session_budget_exceeded",),
                    )
                ],
                usage=usage,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                confidence=1.0,
                warnings=["Session cost cap exceeded."],
                session_id=ledger.session_id,
            )

        # Stage 1: Input hygiene, prompt-injection, safety, and remit guardrails
        normalized_query, trace = self.guardrails.check_input(query)
        last = trace[-1]
        if not last.allowed:
            answer = _REFUSAL_TEMPLATES.get(last.action, _REFUSAL_TEMPLATES["refuse_off_topic"])
            stages = [
                StageUsage("guardrail", estimate_tokens(normalized_query), estimate_tokens(answer)),
            ]
            usage = build_usage_report(
                model=self.config.model,
                provider=self.config.provider,
                stages=stages,
                pricing_table=self.config.pricing_table,
            )
            ledger.record(usage, last.action)
            return AssistantResponse(
                query=query,
                answer=answer,
                action=last.action,
                grounded=True,
                citations=[],
                retrieved=[],
                guardrail_trace=trace,
                usage=usage,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                confidence=max(0.75, last.risk_score),
                warnings=warnings,
                session_id=ledger.session_id,
            )

        # Stage 2: Hybrid retrieval over policy corpus
        retrieved = self.retriever.search(normalized_query, top_k=self.config.retrieval_top_k)

        # Stage 3: Grounding / abstention gate
        grounding_decision = self.guardrails.check_grounding(
            retrieved=retrieved,
            min_score=self.config.retrieval_min_score,
            min_term_coverage=self.config.retrieval_min_term_coverage,
        )
        trace.append(grounding_decision)
        context_text = "\n\n".join(r.chunk.to_context_block() for r in retrieved)

        if not grounding_decision.allowed:
            answer = (
                "I don't have documented information covering that specific Northstar Cloud topic "
                "in my published policy knowledge base, so I won't guess. "
                "Please contact support@northstarcloud.example or check the Northstar Console for confirmation."
            )
            stages = [
                StageUsage("guardrail", estimate_tokens(normalized_query), 0),
                StageUsage("retrieval_context", estimate_tokens(context_text), 0),
                StageUsage("generation", 0, estimate_tokens(answer)),
            ]
            usage = build_usage_report(
                model=self.config.model,
                provider=self.config.provider,
                stages=stages,
                pricing_table=self.config.pricing_table,
            )
            ledger.record(usage, "abstain")
            return AssistantResponse(
                query=query,
                answer=answer,
                action="abstain",
                grounded=True,
                citations=[],
                retrieved=retrieved,
                guardrail_trace=trace,
                usage=usage,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                confidence=round(1.0 - (retrieved[0].score if retrieved else 0.0), 4),
                warnings=warnings,
                session_id=ledger.session_id,
            )

        # Stage 4: Request token budget check before synthesis
        sys_tokens = estimate_tokens(self.config.system_prompt)
        query_tokens = estimate_tokens(normalized_query)
        context_tokens = estimate_tokens(context_text)
        projected_in = sys_tokens + query_tokens + context_tokens
        if projected_in > self.config.max_request_tokens:
            answer = _REFUSAL_TEMPLATES["refuse_budget"]
            stages = [
                StageUsage("guardrail", query_tokens, estimate_tokens(answer)),
                StageUsage("retrieval_context", context_tokens, 0),
            ]
            usage = build_usage_report(
                model=self.config.model,
                provider=self.config.provider,
                stages=stages,
                pricing_table=self.config.pricing_table,
            )
            ledger.record(usage, "refuse_budget")
            return AssistantResponse(
                query=query,
                answer=answer,
                action="refuse_budget",
                grounded=True,
                citations=[],
                retrieved=retrieved,
                guardrail_trace=trace,
                usage=usage,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                confidence=1.0,
                warnings=["Request token budget exceeded."],
                session_id=ledger.session_id,
            )

        # Stage 5: Grounded synthesis (local extractive or OpenAI-compatible)
        synth = synthesize_answer(normalized_query, retrieved, self.config)

        # Stage 6: Output guardrail (citation verification & secret redaction)
        allowed_citations = {r.chunk.section_id for r in retrieved}
        clean_answer, citations, output_decision = self.guardrails.check_output(
            synth.text, allowed_citations
        )
        trace.append(output_decision)

        # If provider omitted a citation in local/remote text, fall back to grounding notice.
        if not citations:
            top_id = retrieved[0].chunk.section_id
            clean_answer = f"{clean_answer} [{top_id}]"
            citations = [top_id]
            warnings.append("Primary source citation appended automatically.")

        out_tokens = estimate_tokens(clean_answer)
        stages = [
            StageUsage("guardrail", query_tokens, 0),
            StageUsage("retrieval_context", context_tokens, 0),
            StageUsage("generation", sys_tokens, out_tokens),
        ]
        usage = build_usage_report(
            model=self.config.model,
            provider=self.config.provider,
            stages=stages,
            pricing_table=self.config.pricing_table,
            reported_input_tokens=synth.reported_input_tokens,
            reported_output_tokens=synth.reported_output_tokens,
        )
        ledger.record(usage, "answer")

        return AssistantResponse(
            query=query,
            answer=clean_answer,
            action="answer",
            grounded=True,
            citations=citations,
            retrieved=retrieved,
            guardrail_trace=trace,
            usage=usage,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            confidence=min(0.99, retrieved[0].score + 0.12),
            warnings=warnings,
            session_id=ledger.session_id,
        )

    def kb_summary(self) -> dict[str, object]:
        """Return summary metadata for the loaded knowledge base."""
        categories: dict[str, int] = {}
        docs: set[str] = set()
        for chunk in self.retriever.chunks:
            categories[chunk.category] = categories.get(chunk.category, 0) + 1
            docs.add(chunk.doc_id)
        return {
            "documents": len(docs),
            "sections": len(self.retriever.chunks),
            "categories": categories,
            "provider": self.config.provider,
            "model": self.config.model,
            "retrieval_min_score": self.config.retrieval_min_score,
            "max_session_cost_usd": self.config.max_session_cost_usd,
        }
