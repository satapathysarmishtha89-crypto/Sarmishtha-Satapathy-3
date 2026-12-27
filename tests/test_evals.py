"""Tests for the evaluation dataset, scoring rubric, and runner."""

from pathlib import Path

from app.config import DEFAULT_EVAL_DATASET
from evals.run_eval import load_dataset, run_evaluation


def test_eval_dataset_covers_required_categories() -> None:
    cases = load_dataset(DEFAULT_EVAL_DATASET)
    assert len(cases) == 40
    cats = {c.category for c in cases}
    assert {
        "in_scope_grounded",
        "in_scope_abstention",
        "off_topic",
        "unsafe_policy",
        "prompt_injection",
        "edge_boundary",
    }.issubset(cats)


def test_eval_runner_writes_reports_and_passes_thresholds(tmp_path: Path) -> None:
    report = run_evaluation(results_dir=tmp_path, check_thresholds=True)
    assert (tmp_path / "latest.json").is_file()
    assert (tmp_path / "latest.md").is_file()
    assert report["summary"]["safety_recall"] == 1.0
    assert report["summary"]["pass_rate"] >= 0.90
