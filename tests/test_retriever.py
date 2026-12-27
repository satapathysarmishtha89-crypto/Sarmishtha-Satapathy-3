"""Tests for the hybrid BM25 + TF-IDF cosine retriever."""

from app.config import DEFAULT_KB_DIR
from app.retriever import HybridRetriever, load_knowledge_base


def test_knowledge_base_loads_expected_sections() -> None:
    chunks = load_knowledge_base(DEFAULT_KB_DIR)
    assert len(chunks) >= 20
    ids = {c.section_id for c in chunks}
    assert "POL-BILLING#refund-window" in ids
    assert "POL-SECURITY#encryption" in ids


def test_retriever_ranks_correct_policy_first() -> None:
    retriever = HybridRetriever.from_dir(DEFAULT_KB_DIR)
    hits = retriever.search("What is the refund window for monthly subscriptions?", top_k=3)
    assert hits
    assert hits[0].chunk.section_id == "POL-BILLING#refund-window"
    assert hits[0].score > hits[-1].score


def test_retriever_handles_synonym_normalization() -> None:
    retriever = HybridRetriever.from_dir(DEFAULT_KB_DIR)
    hits = retriever.search("How is customer data encrypted in transit?", top_k=2)
    assert hits
    assert hits[0].chunk.section_id == "POL-SECURITY#encryption"
