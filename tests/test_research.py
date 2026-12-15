import json
from pathlib import Path

import pytest

from fxbot.research.governance import assess_promotion
from fxbot.research.models import (
    can_process_source,
    stable_source_id,
    validate_candidate,
    validate_concept,
    validate_experiment,
    validate_source,
)
from fxbot.research.store import list_records, load_record, research_status, save_record


def source_record(**overrides):
    record = {
        "source_type": "video",
        "title": "A market structure lesson",
        "locator": "https://example.com/video/123",
        "processing_permission": "user_provided",
    }
    record.update(overrides)
    return record


def candidate_record(**overrides):
    record = {
        "candidate_id": "candidate_alpha_v0_1_0",
        "strategy_id": "candidate_alpha",
        "name": "Candidate Alpha",
        "version": "0.1.0",
        "origin": "source_derived",
        "hypothesis": "A testable market behaviour may have positive expectancy in a defined regime.",
        "markets": ["EURUSD"],
        "timeframes": ["15m", "5m"],
        "source_ids": ["src_example"],
        "concept_ids": [],
        "rule_spec": {
            "context": {"description": "Context rule to be formalized."},
            "setup": [{"description": "Setup condition."}],
            "entry": {"description": "Entry trigger."},
            "risk": {"description": "Stop and position-risk rules."},
            "exits": {"description": "Target and exit rules."},
        },
        "execution_status": "not_executable",
    }
    record.update(overrides)
    return record


def experiment_record(**overrides):
    record = {
        "experiment_id": "exp_alpha_001",
        "candidate_id": "candidate_alpha_v0_1_0",
        "strategy_id": "candidate_alpha",
        "strategy_version": "0.1.0",
        "dataset_id": "dukascopy-eurusd-2024-2026",
        "symbol": "EURUSD",
        "timeframe": "15m",
        "period_start": "2024-01-01",
        "period_end": "2026-01-01",
        "transaction_costs": {
            "spread_pips": 0.8,
            "slippage_pips": 0.1,
            "commission_pips": 0.0,
            "included": True,
        },
        "metrics": {
            "train": {"trades": 220, "profit_factor": 1.35, "expectancy_r": 0.10, "max_drawdown_pct": 12.0},
            "validation": {"trades": 110, "profit_factor": 1.28, "expectancy_r": 0.08, "max_drawdown_pct": 11.0},
            "out_of_sample": {"trades": 120, "profit_factor": 1.26, "expectancy_r": 0.07, "max_drawdown_pct": 13.0},
        },
        "quality_checks": {
            "no_lookahead_passed": True,
            "data_leakage_checked": True,
            "walk_forward_passed": True,
        },
    }
    record.update(overrides)
    return record


def test_source_identity_is_stable_and_permission_is_explicit():
    first = stable_source_id("https://example.com/a", "Lesson")
    second = stable_source_id("https://example.com/a", "Lesson")
    assert first == second
    assert can_process_source(validate_source(source_record()))
    assert not can_process_source(validate_source(source_record(processing_permission="unknown")))
    assert not can_process_source(validate_source(source_record(processing_permission="restricted")))


def test_concept_requires_traceable_source_evidence():
    concept = {
        "concept_id": "concept_liquidity_sweep",
        "name": "Liquidity sweep",
        "description": "A candidate concept to test, not a proven market law.",
        "category": "market_structure",
        "source_ids": ["src_example"],
        "evidence": [{"source_id": "src_example", "excerpt": "A short attributed excerpt."}],
    }
    assert validate_concept(concept)["review_status"] == "unreviewed"
    concept["evidence"][0]["source_id"] = "unknown_source"
    with pytest.raises(ValueError, match="source_ids"):
        validate_concept(concept)


def test_candidate_requires_structured_sections_and_never_executes_code():
    candidate = validate_candidate(candidate_record())
    assert candidate["execution_status"] == "not_executable"
    bad = candidate_record(rule_spec={"entry": "__import__('os').system('echo unsafe')"})
    with pytest.raises(ValueError, match="rule_spec.context"):
        validate_candidate(bad)
    bad = candidate_record(execution_status="executable")
    with pytest.raises(ValueError, match="adapter"):
        validate_candidate(bad)


def test_experiment_gate_is_conservative_and_does_not_promote():
    experiment = validate_experiment(experiment_record())
    decision = assess_promotion(experiment)
    assert decision["eligible_for_independent_review"] is True
    assert "does not validate a strategy" in decision["important"]

    weak = experiment_record()
    weak["metrics"]["out_of_sample"]["trades"] = 24
    weak["quality_checks"]["walk_forward_passed"] = False
    decision = assess_promotion(weak)
    assert decision["eligible_for_independent_review"] is False
    assert any("sample too small" in reason for reason in decision["reasons"])
    assert any("walk-forward" in reason for reason in decision["reasons"])


def test_missing_transaction_costs_and_lookahead_check_block_review():
    experiment = experiment_record()
    experiment["transaction_costs"]["included"] = False
    experiment["quality_checks"]["no_lookahead_passed"] = False
    decision = assess_promotion(experiment)
    assert not decision["eligible_for_independent_review"]
    assert any("transaction costs" in reason for reason in decision["reasons"])
    assert any("no-lookahead" in reason for reason in decision["reasons"])


def test_store_is_atomic_validated_and_immutable_by_default(tmp_path):
    saved = save_record(tmp_path, "sources", source_record())
    source_id = json.loads(saved.read_text(encoding="utf-8"))["source_id"]
    loaded = load_record(tmp_path, "sources", source_id)
    assert loaded["title"] == "A market structure lesson"
    assert len(list_records(tmp_path, "sources")) == 1
    with pytest.raises(FileExistsError):
        save_record(tmp_path, "sources", source_record())
    assert research_status(tmp_path)["counts"]["sources"] == 1


def test_store_rejects_path_traversal_ids():
    with pytest.raises(ValueError, match="unsupported characters"):
        validate_candidate(candidate_record(strategy_id="../outside"))


def test_store_enforces_source_and_candidate_version_references(tmp_path):
    source_path = save_record(tmp_path, "sources", source_record())
    source_id = source_path.stem

    candidate = candidate_record(source_ids=[source_id])
    candidate_path = save_record(tmp_path, "candidates", candidate)
    assert candidate_path.stem == "candidate_alpha_v0_1_0"

    with pytest.raises(FileExistsError):
        save_record(tmp_path, "candidates", candidate, overwrite=True)

    missing_candidate = experiment_record(candidate_id="missing_candidate")
    with pytest.raises(ValueError, match="missing candidate"):
        save_record(tmp_path, "experiments", missing_candidate)

    experiment = experiment_record()
    experiment_path = save_record(tmp_path, "experiments", experiment)
    assert experiment_path.stem == "exp_alpha_001"


def test_existing_kfx_strategy_is_registered_as_an_unvalidated_baseline():
    path = Path(__file__).resolve().parents[1] / ".research" / "candidates" / "kfx_smc_baseline_v1.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    candidate = validate_candidate(record)

    assert candidate["strategy_id"] == "kfx_smc"
    assert candidate["status"] == "testing"
    assert candidate["execution_status"] == "adapter_required"
    assert {"4h", "15m", "5m"}.issubset(set(candidate["timeframes"]))
    assert len(candidate["markets"]) == 31
