from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from fxbot.research.extraction import extract_source
from fxbot.research.models import validate_extraction
from fxbot.research.providers import OpenAICompatibleProvider, provider_from_env
from fxbot.research.store import load_record, save_record
from fxbot.research.ingest import import_local_file


class FakeProvider:
    provider_name = "test"
    model = "fake-model"

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.prompts = []

    def complete_json(self, system_prompt, user_prompt):
        self.prompts.append((system_prompt, user_prompt))
        return self.outputs.pop(0)


def make_source(tmp_path, content="Wait for a confirmed break of structure.\nUse a stop beyond the swing."):
    path = tmp_path / "lesson.txt"
    path.write_text(content, encoding="utf-8")
    imported = import_local_file(path, root=tmp_path / ".research", source_type="transcript")
    return imported["source_id"], imported


def output_for(content):
    return {
        "concepts": [{
            "name": "Break of structure",
            "category": "market_structure",
            "description": "The source describes a confirmed break of structure.",
            "confidence": 0.91,
            "evidence": ["confirmed break of structure"],
        }],
        "claims": [{
            "statement": "The source recommends waiting for a confirmed break of structure.",
            "claim_type": "prescriptive",
            "stance": "positive",
            "support_level": "direct",
            "confidence": 0.94,
            "caveats": [],
            "evidence": ["Wait for a confirmed break of structure."],
        }],
        "candidate_rules": [{
            "name": "Structure confirmation",
            "rule_type": "setup",
            "statement": "Wait for a confirmed break of structure.",
            "conditions": ["A break of structure must be confirmed."],
            "missing_details": ["The source does not define the confirmation method."],
            "confidence": 0.88,
            "evidence": ["Wait for a confirmed break of structure."],
        }],
        "uncertainties": [{
            "topic": "Confirmation definition",
            "reason": "The source does not define how confirmation is measured.",
            "evidence": [],
        }],
        "contradictions": [],
    }


def test_extraction_stores_exact_offsets_and_keeps_rules_non_executable(tmp_path):
    source_id, imported = make_source(tmp_path)
    provider = FakeProvider([output_for("")])
    result = extract_source(str(tmp_path / ".research"), source_id, provider)

    record = load_record(tmp_path / ".research", "extractions", result["extraction_id"])
    assert record["status"] == "needs_review"
    assert record["source_sha256"] == imported["content_sha256"]
    assert record["claims"][0]["verification_status"] == "not_independently_verified"
    assert record["candidate_rules"][0]["execution_status"] == "not_executable"
    evidence = record["claims"][0]["evidence"][0]
    assert evidence["excerpt"] == "Wait for a confirmed break of structure."
    content = (tmp_path / ".research" / "content" / f"{record['source_sha256']}.txt").read_text()
    assert content[evidence["char_start"]:evidence["char_end"]] == evidence["excerpt"]
    assert evidence["line_start"] == 1


def test_extraction_rejects_model_made_up_evidence_and_saves_nothing(tmp_path):
    source_id, _ = make_source(tmp_path)
    output = output_for("")
    output["claims"][0]["evidence"] = ["The source guarantees a 95% win rate."]
    provider = FakeProvider([output])

    with pytest.raises(ValueError, match="does not exactly match"):
        extract_source(str(tmp_path / ".research"), source_id, provider)
    assert list((tmp_path / ".research" / "extractions").glob("*.json")) == []


def test_extraction_rejects_sources_without_processing_permission(tmp_path):
    source_id, _ = make_source(tmp_path)
    source_path = tmp_path / ".research" / "sources" / f"{source_id}.json"
    source = json.loads(source_path.read_text())
    source["processing_permission"] = "unknown"
    source_path.write_text(json.dumps(source))
    provider = FakeProvider([])

    with pytest.raises(PermissionError, match="blocked"):
        extract_source(str(tmp_path / ".research"), source_id, provider)
    assert provider.outputs == []


def test_extraction_persists_across_chunks_and_offsets_contradictions(tmp_path):
    first = (
        "The setup is valid only after confirmation.\n"
        "The setup is valid before confirmation.\n"
    )
    source_file = tmp_path / "lesson.txt"
    source_file.write_text(first + ("x" * 600), encoding="utf-8")
    imported = import_local_file(
        source_file, root=tmp_path / ".research", source_type="transcript"
    )
    source_id = imported["source_id"]

    first_output = {
        "concepts": [],
        "claims": [
            {
                "statement": "The setup is valid only after confirmation.",
                "claim_type": "prescriptive", "stance": "positive",
                "support_level": "direct", "confidence": 0.9, "caveats": [],
                "evidence": ["The setup is valid only after confirmation."],
            },
            {
                "statement": "The setup is valid before confirmation.",
                "claim_type": "prescriptive", "stance": "positive",
                "support_level": "direct", "confidence": 0.9, "caveats": [],
                "evidence": ["The setup is valid before confirmation."],
            },
        ],
        "candidate_rules": [],
        "uncertainties": [],
        "contradictions": [{
            "claim_a_index": 0, "claim_b_index": 1,
            "explanation": "The statements disagree about whether confirmation is required.",
        }],
    }
    second_output = {
        "concepts": [], "claims": [], "candidate_rules": [],
        "uncertainties": [], "contradictions": [],
    }
    provider = FakeProvider([first_output, second_output])

    result = extract_source(str(tmp_path / ".research"), source_id, provider, chunk_chars=500)
    record = load_record(tmp_path / ".research", "extractions", result["extraction_id"])
    assert record["chunk_count"] == 2
    assert len(record["claims"]) == 2
    assert record["contradictions"][0]["claim_a_index"] == 0
    assert record["contradictions"][0]["claim_b_index"] == 1

def test_extraction_validator_rejects_review_or_execution_promotion():
    evidence = [{"excerpt": "quote", "char_start": 0, "char_end": 5, "line_start": 1, "line_end": 1}]
    base = {
        "extraction_id": "ext_test_001",
        "source_id": "src_test",
        "source_sha256": hashlib.sha256(b"quote").hexdigest(),
        "provider_name": "test",
        "model_name": "fake",
        "extractor_version": "0.1.0",
        "prompt_version": "1",
        "chunk_count": 1,
        "status": "needs_review",
        "concepts": [],
        "claims": [],
        "candidate_rules": [{
            "name": "Rule",
            "rule_type": "entry",
            "statement": "Wait for entry.",
            "conditions": [],
            "missing_details": [],
            "confidence": 0.5,
            "evidence": evidence,
            "execution_status": "not_executable",
            "chunk_index": 0,
        }],
        "uncertainties": [],
        "contradictions": [],
    }
    assert validate_extraction(base)["status"] == "needs_review"
    bad = dict(base, status="approved")
    with pytest.raises(ValueError, match="needs_review"):
        validate_extraction(bad)
    bad_rule = dict(base)
    bad_rule["candidate_rules"] = [dict(base["candidate_rules"][0], execution_status="executable")]
    with pytest.raises(ValueError, match="not_executable"):
        validate_extraction(bad_rule)


def test_provider_requires_explicit_configuration(monkeypatch):
    for name in ("KFX_LLM_BASE_URL", "KFX_LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match="KFX_LLM_BASE_URL"):
        provider_from_env()


def test_provider_blocks_remote_plain_http_and_builds_chat_endpoint():
    with pytest.raises(ValueError, match="HTTPS"):
        OpenAICompatibleProvider("http://example.com/v1", "model")
    provider = OpenAICompatibleProvider("http://localhost:11434/v1/", "qwen2.5:3b")
    assert provider.endpoint == "http://localhost:11434/v1/chat/completions"



def test_registry_rechecks_evidence_offsets_against_original_source(tmp_path):
    source_id, _ = make_source(tmp_path)
    provider = FakeProvider([output_for("")])
    result = extract_source(str(tmp_path / ".research"), source_id, provider)
    record = load_record(tmp_path / ".research", "extractions", result["extraction_id"])
    evidence = record["claims"][0]["evidence"][0]
    evidence["char_start"] += 1
    evidence["char_end"] += 1

    with pytest.raises(ValueError, match="offsets do not match source text"):
        save_record(tmp_path / ".research", "extractions", record)


def test_provider_parses_openai_compatible_json_completion(monkeypatch):
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, limit):
            return json.dumps({
                "choices": [{
                    "message": {"content": json.dumps({"ok": True})}
                }]
            }).encode("utf-8")

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["auth"] = request.get_header("Authorization")
        captured["timeout"] = timeout
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        return FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    provider = OpenAICompatibleProvider(
        "https://api.example.test/v1", "test-model", api_key="test-token", timeout=7
    )
    assert provider.complete_json("system", "user") == {"ok": True}
    assert captured["url"] == "https://api.example.test/v1/chat/completions"
    assert captured["auth"] == "Bearer test-token"
    assert captured["timeout"] == 7
    assert captured["payload"]["response_format"] == {"type": "json_object"}
