"""Tests for token estimation, cost calculation, and session budgets."""

from app.metering import SessionLedger, build_usage_report, compute_cost_usd, estimate_tokens
from app.models import StageUsage


def test_estimate_tokens_scales_with_length() -> None:
    assert estimate_tokens("") == 0
    short = estimate_tokens("Hello world")
    long = estimate_tokens("Hello world " * 20)
    assert short > 0
    assert long > short * 10


def test_compute_cost_usd_matches_pricing_table() -> None:
    cost = compute_cost_usd(1_000_000, 1_000_000, "gpt-4o-mini")
    assert abs(cost - 0.75) < 1e-9
    local_cost = compute_cost_usd(5000, 1000, "local-extractive")
    assert local_cost == 0.0


def test_usage_report_prefers_provider_reported_tokens() -> None:
    stages = [StageUsage("generation", 100, 50)]
    report = build_usage_report(
        model="gpt-4o-mini",
        provider="openai",
        stages=stages,
        reported_input_tokens=123,
        reported_output_tokens=45,
    )
    assert report.cost_source == "provider_reported"
    assert report.input_tokens == 123
    assert report.output_tokens == 45
    assert report.total_tokens == 168


def test_session_ledger_accumulates_turns() -> None:
    ledger = SessionLedger(session_id="s1")
    r1 = build_usage_report(
        model="gpt-4o-mini",
        provider="local",
        stages=[StageUsage("guardrail", 10, 20)],
    )
    ledger.record(r1, "answer")
    ledger.record(r1, "refuse_off_topic")
    assert ledger.turns == 2
    assert ledger.total_tokens == 60
    assert ledger.total_cost_usd > 0
