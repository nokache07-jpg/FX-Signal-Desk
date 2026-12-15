"""Validated data contracts for research sources, concepts, strategies and experiments.

This module deliberately stores declarative data only. It never evaluates Python
code or executes instructions contained in research material.
"""
from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime, timezone
from typing import Any, Mapping


SCHEMA_VERSION = 1

SOURCE_TYPES = {
    "video", "webpage", "article", "book", "paper", "podcast",
    "dataset", "transcript", "user_note",
}
PROCESSING_PERMISSIONS = {
    "unknown", "public_domain", "open_license", "licensed",
    "user_provided", "permission_granted", "restricted",
}
PROCESSABLE_PERMISSIONS = {
    "public_domain", "open_license", "licensed",
    "user_provided", "permission_granted",
}
INGESTION_STATUSES = {
    "registered", "queued", "imported", "extracted",
    "reviewed", "blocked", "failed",
}
CONCEPT_CATEGORIES = {
    "market_structure", "entry", "exit", "risk", "filter",
    "regime", "execution", "psychology", "other",
}
CONCEPT_REVIEW_STATUSES = {"unreviewed", "reviewed", "disputed"}
STRATEGY_ORIGINS = {
    "manual_baseline", "source_derived", "market_derived",
    "hybrid", "researcher_generated",
}
CANDIDATE_STATUSES = {
    "draft", "needs_implementation", "implemented", "testing",
    "validated", "rejected", "retired",
}
EXECUTION_STATUSES = {"not_executable", "adapter_required", "executable"}
TIMEFRAMES = {
    "1m", "2m", "3m", "5m", "10m", "15m", "30m",
    "1h", "2h", "4h", "6h", "8h", "12h", "1d", "1w", "1M",
}
ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
SHA256_PATTERN = re.compile(r"^[a-fA-F0-9]{64}$")


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def stable_source_id(locator: str, title: str = "") -> str:
    """Create a reproducible source key without exposing the full URL in a filename."""
    if not isinstance(locator, str) or not locator.strip():
        raise ValueError("source locator must be a non-empty string")
    material = f"{locator.strip()}\n{title.strip() if isinstance(title, str) else ''}"
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()[:20]
    return f"src_{digest}"


def _text(value: Any, field: str, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _text_list(value: Any, field: str, *, minimum: int = 0) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list")
    result = []
    for item in value:
        result.append(_text(item, field))
    if len(result) < minimum:
        raise ValueError(f"{field} must contain at least {minimum} item(s)")
    if len(set(result)) != len(result):
        raise ValueError(f"{field} must not contain duplicates")
    return result


def _number(value: Any, field: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite")
    if minimum is not None and result < minimum:
        raise ValueError(f"{field} must be at least {minimum}")
    return result


def _timestamp(value: Any, field: str) -> str:
    text = _text(value, field)
    candidate = text.replace("Z", "+00:00")
    try:
        datetime.fromisoformat(candidate)
    except ValueError as exc:
        raise ValueError(f"{field} must be an ISO-8601 date or timestamp") from exc
    return text


def _json_value(value: Any, field: str, depth: int = 0) -> None:
    """Reject non-JSON values, non-finite numbers and excessively deep rule trees."""
    if depth > 20:
        raise ValueError(f"{field} exceeds maximum nesting depth")
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{field} contains a non-finite number")
        return
    if isinstance(value, list):
        for item in value:
            _json_value(item, field, depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{field} object keys must be strings")
            _json_value(item, field, depth + 1)
        return
    raise ValueError(f"{field} must contain JSON-compatible values only")


def validate_source(record: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        raise ValueError("source record must be an object")
    result = dict(record)
    result["schema_version"] = SCHEMA_VERSION
    result["source_type"] = _text(result.get("source_type"), "source_type")
    if result["source_type"] not in SOURCE_TYPES:
        raise ValueError(f"source_type must be one of: {', '.join(sorted(SOURCE_TYPES))}")
    result["title"] = _text(result.get("title"), "title")
    result["locator"] = _text(result.get("locator"), "locator")
    result["source_id"] = _text(
        result.get("source_id") or stable_source_id(result["locator"], result["title"]),
        "source_id",
    )
    if not ID_PATTERN.fullmatch(result["source_id"]):
        raise ValueError("source_id contains unsupported characters")
    permission = _text(result.get("processing_permission", "unknown"), "processing_permission")
    if permission not in PROCESSING_PERMISSIONS:
        raise ValueError("processing_permission is not supported")
    result["processing_permission"] = permission
    status = _text(result.get("ingestion_status", "registered"), "ingestion_status")
    if status not in INGESTION_STATUSES:
        raise ValueError("ingestion_status is not supported")
    result["ingestion_status"] = status
    for field in ("creator", "published_at", "language", "notes", "content_location"):
        if field in result and result[field] is not None:
            result[field] = _text(result[field], field)
    if result.get("content_sha256"):
        digest = _text(result["content_sha256"], "content_sha256")
        if not SHA256_PATTERN.fullmatch(digest):
            raise ValueError("content_sha256 must be a 64-character SHA-256 hex digest")
        result["content_sha256"] = digest.lower()
    result["created_at"] = _timestamp(result.get("created_at", utc_now_iso()), "created_at")
    return result


def can_process_source(record: Mapping[str, Any]) -> bool:
    """Return true only when processing permission is explicitly documented."""
    source = validate_source(record)
    return source["processing_permission"] in PROCESSABLE_PERMISSIONS


def validate_concept(record: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        raise ValueError("concept record must be an object")
    result = dict(record)
    result["schema_version"] = SCHEMA_VERSION
    result["concept_id"] = _text(result.get("concept_id"), "concept_id")
    if not ID_PATTERN.fullmatch(result["concept_id"]):
        raise ValueError("concept_id contains unsupported characters")
    result["name"] = _text(result.get("name"), "name")
    result["description"] = _text(result.get("description"), "description")
    result["category"] = _text(result.get("category"), "category")
    if result["category"] not in CONCEPT_CATEGORIES:
        raise ValueError("unsupported concept category")
    result["source_ids"] = _text_list(result.get("source_ids", []), "source_ids", minimum=1)
    evidence = result.get("evidence", [])
    if not isinstance(evidence, list):
        raise ValueError("evidence must be a list")
    for item in evidence:
        if not isinstance(item, dict):
            raise ValueError("each evidence item must be an object")
        source_id = _text(item.get("source_id"), "evidence.source_id")
        if source_id not in result["source_ids"]:
            raise ValueError("evidence source_id must appear in source_ids")
        _text(item.get("excerpt"), "evidence.excerpt")
        if "location" in item and item["location"] is not None:
            _text(item["location"], "evidence.location")
        _json_value(item, "evidence")
    result["evidence"] = evidence
    confidence = _number(result.get("confidence", 0.5), "confidence", minimum=0.0)
    if confidence > 1.0:
        raise ValueError("confidence must not exceed 1.0")
    result["confidence"] = confidence
    review = _text(result.get("review_status", "unreviewed"), "review_status")
    if review not in CONCEPT_REVIEW_STATUSES:
        raise ValueError("unsupported review_status")
    result["review_status"] = review
    result["created_at"] = _timestamp(result.get("created_at", utc_now_iso()), "created_at")
    return result


def validate_candidate(record: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        raise ValueError("candidate record must be an object")
    result = dict(record)
    result["schema_version"] = SCHEMA_VERSION
    result["candidate_id"] = _text(result.get("candidate_id"), "candidate_id")
    if not ID_PATTERN.fullmatch(result["candidate_id"]):
        raise ValueError("candidate_id contains unsupported characters")
    result["strategy_id"] = _text(result.get("strategy_id"), "strategy_id")
    if not ID_PATTERN.fullmatch(result["strategy_id"]):
        raise ValueError("strategy_id contains unsupported characters")
    for field in ("name", "version", "hypothesis"):
        result[field] = _text(result.get(field), field)
    result["origin"] = _text(result.get("origin"), "origin")
    if result["origin"] not in STRATEGY_ORIGINS:
        raise ValueError("unsupported strategy origin")
    status = _text(result.get("status", "draft"), "status")
    if status not in CANDIDATE_STATUSES:
        raise ValueError("unsupported candidate status")
    result["status"] = status
    execution = _text(result.get("execution_status", "not_executable"), "execution_status")
    if execution not in EXECUTION_STATUSES:
        raise ValueError("unsupported execution_status")
    result["execution_status"] = execution
    markets = _text_list(result.get("markets", []), "markets", minimum=1)
    result["markets"] = [symbol.upper().replace("/", "") for symbol in markets]
    timeframes = _text_list(result.get("timeframes", []), "timeframes", minimum=1)
    invalid = sorted(set(timeframes) - TIMEFRAMES)
    if invalid:
        raise ValueError(f"unsupported timeframes: {', '.join(invalid)}")
    result["timeframes"] = timeframes
    result["source_ids"] = _text_list(result.get("source_ids", []), "source_ids")
    result["concept_ids"] = _text_list(result.get("concept_ids", []), "concept_ids")
    if result["origin"] == "source_derived" and not result["source_ids"]:
        raise ValueError("source_derived candidates must cite at least one source")
    rule_spec = result.get("rule_spec")
    if not isinstance(rule_spec, dict):
        raise ValueError("rule_spec must be a JSON object")
    required_sections = ("context", "setup", "entry", "risk", "exits")
    for section in required_sections:
        if section not in rule_spec or rule_spec[section] in (None, "", [], {}):
            raise ValueError(f"rule_spec.{section} is required and cannot be empty")
    _json_value(rule_spec, "rule_spec")
    if execution == "executable":
        raise ValueError(
            "execution_status cannot be executable until a supported strategy adapter exists"
        )
    result["rule_spec"] = rule_spec
    result["created_at"] = _timestamp(result.get("created_at", utc_now_iso()), "created_at")
    if "notes" in result and result["notes"] is not None:
        result["notes"] = _text(result["notes"], "notes")
    return result


def validate_experiment(record: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        raise ValueError("experiment record must be an object")
    result = dict(record)
    result["schema_version"] = SCHEMA_VERSION
    for field in ("experiment_id", "candidate_id", "strategy_id", "strategy_version", "dataset_id", "symbol", "timeframe"):
        result[field] = _text(result.get(field), field)
    if not ID_PATTERN.fullmatch(result["experiment_id"]):
        raise ValueError("experiment_id contains unsupported characters")
    if not ID_PATTERN.fullmatch(result["candidate_id"]):
        raise ValueError("candidate_id contains unsupported characters")
    if result["timeframe"] not in TIMEFRAMES:
        raise ValueError("unsupported experiment timeframe")
    result["symbol"] = result["symbol"].upper().replace("/", "")
    start = _timestamp(result.get("period_start"), "period_start")
    end = _timestamp(result.get("period_end"), "period_end")
    start_dt = datetime.fromisoformat(start.replace("Z", "+00:00"))
    end_dt = datetime.fromisoformat(end.replace("Z", "+00:00"))
    if start_dt.tzinfo is None and end_dt.tzinfo is not None:
        start_dt = start_dt.replace(tzinfo=timezone.utc)
    if start_dt.tzinfo is not None and end_dt.tzinfo is None:
        end_dt = end_dt.replace(tzinfo=timezone.utc)
    if start_dt >= end_dt:
        raise ValueError("period_start must be earlier than period_end")
    result["period_start"], result["period_end"] = start, end

    costs = result.get("transaction_costs")
    if not isinstance(costs, dict):
        raise ValueError("transaction_costs must be an object")
    for field in ("spread_pips", "slippage_pips", "commission_pips"):
        costs[field] = _number(costs.get(field), f"transaction_costs.{field}", minimum=0.0)
    if not isinstance(costs.get("included"), bool):
        raise ValueError("transaction_costs.included must be true or false")
    result["transaction_costs"] = costs

    metrics = result.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("metrics must be an object")
    for split in ("train", "validation", "out_of_sample"):
        values = metrics.get(split)
        if not isinstance(values, dict):
            raise ValueError(f"metrics.{split} must be an object")
        trades = values.get("trades")
        if isinstance(trades, bool) or not isinstance(trades, int) or trades < 0:
            raise ValueError(f"metrics.{split}.trades must be a non-negative integer")
        pf = values.get("profit_factor")
        if pf is not None:
            values["profit_factor"] = _number(pf, f"metrics.{split}.profit_factor", minimum=0.0)
        values["expectancy_r"] = _number(values.get("expectancy_r"), f"metrics.{split}.expectancy_r")
        values["max_drawdown_pct"] = _number(
            values.get("max_drawdown_pct"), f"metrics.{split}.max_drawdown_pct", minimum=0.0
        )
    result["metrics"] = metrics

    checks = result.get("quality_checks")
    if not isinstance(checks, dict):
        raise ValueError("quality_checks must be an object")
    for field in ("no_lookahead_passed", "data_leakage_checked", "walk_forward_passed"):
        if not isinstance(checks.get(field), bool):
            raise ValueError(f"quality_checks.{field} must be true or false")
    result["quality_checks"] = checks
    result["created_at"] = _timestamp(result.get("created_at", utc_now_iso()), "created_at")
    if "notes" in result and result["notes"] is not None:
        result["notes"] = _text(result["notes"], "notes")
    _json_value(result, "experiment")
    return result


def validate_extraction(record: Mapping[str, Any]) -> dict[str, Any]:
    """Validate an immutable, evidence-linked AI extraction; never validate truth."""
    if not isinstance(record, Mapping):
        raise ValueError("extraction record must be an object")
    result = dict(record)
    result["schema_version"] = SCHEMA_VERSION
    result["extraction_id"] = _text(result.get("extraction_id"), "extraction_id")
    if not ID_PATTERN.fullmatch(result["extraction_id"]):
        raise ValueError("extraction_id contains unsupported characters")
    result["source_id"] = _text(result.get("source_id"), "source_id")
    if not ID_PATTERN.fullmatch(result["source_id"]):
        raise ValueError("source_id contains unsupported characters")
    digest = _text(result.get("source_sha256"), "source_sha256")
    if not SHA256_PATTERN.fullmatch(digest):
        raise ValueError("source_sha256 must be a 64-character SHA-256 digest")
    result["source_sha256"] = digest.lower()
    for field in ("provider_name", "model_name", "extractor_version", "prompt_version"):
        result[field] = _text(result.get(field), field)
    if result.get("status") != "needs_review":
        raise ValueError("AI extractions must remain in needs_review status")
    chunks = result.get("chunk_count")
    if isinstance(chunks, bool) or not isinstance(chunks, int) or chunks < 1:
        raise ValueError("chunk_count must be a positive integer")

    def validate_evidence(items: Any, field: str, *, required: bool = True) -> list[dict[str, Any]]:
        if not isinstance(items, list):
            raise ValueError(f"{field} must be a list")
        if required and not items:
            raise ValueError(f"{field} must include evidence")
        normalised = []
        for evidence in items:
            if not isinstance(evidence, Mapping):
                raise ValueError(f"{field} entries must be objects")
            excerpt = _text(evidence.get("excerpt"), f"{field}.excerpt")
            start = evidence.get("char_start")
            end = evidence.get("char_end")
            line_start = evidence.get("line_start")
            line_end = evidence.get("line_end")
            for value, label in (
                (start, "char_start"), (end, "char_end"),
                (line_start, "line_start"), (line_end, "line_end"),
            ):
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f"{field}.{label} must be a non-negative integer")
            if end <= start or end - start != len(excerpt):
                raise ValueError(f"{field} character offsets do not match excerpt length")
            if line_start < 1 or line_end < line_start:
                raise ValueError(f"{field} line offsets are invalid")
            normalised.append({
                "excerpt": excerpt, "char_start": start, "char_end": end,
                "line_start": line_start, "line_end": line_end,
            })
        return normalised

    def validate_chunk_index(item: Mapping[str, Any], field: str) -> int:
        index = item.get("chunk_index")
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < chunks:
            raise ValueError(f"{field}.chunk_index must reference an existing extraction chunk")
        return index

    concepts = result.get("concepts")
    if not isinstance(concepts, list):
        raise ValueError("concepts must be a list")
    for item in concepts:
        if not isinstance(item, dict):
            raise ValueError("each concept must be an object")
        item["name"] = _text(item.get("name"), "concept.name")
        item["description"] = _text(item.get("description"), "concept.description")
        category = _text(item.get("category"), "concept.category")
        if category not in CONCEPT_CATEGORIES:
            raise ValueError("unsupported extracted concept category")
        item["category"] = category
        item["confidence"] = _number(item.get("confidence"), "concept.confidence", minimum=0.0)
        if item["confidence"] > 1:
            raise ValueError("concept confidence must not exceed 1")
        item["evidence"] = validate_evidence(item.get("evidence"), "concept.evidence")
        validate_chunk_index(item, "concept")

    claims = result.get("claims")
    if not isinstance(claims, list):
        raise ValueError("claims must be a list")
    claim_types = {"descriptive", "prescriptive", "performance", "causal", "opinion", "other"}
    stances = {"positive", "negative", "neutral", "mixed"}
    support_levels = {"direct", "inferred", "unclear"}
    for item in claims:
        if not isinstance(item, dict):
            raise ValueError("each claim must be an object")
        item["statement"] = _text(item.get("statement"), "claim.statement")
        if item.get("claim_type") not in claim_types:
            raise ValueError("unsupported claim_type")
        if item.get("stance") not in stances:
            raise ValueError("unsupported claim stance")
        if item.get("support_level") not in support_levels:
            raise ValueError("unsupported claim support_level")
        item["confidence"] = _number(item.get("confidence"), "claim.confidence", minimum=0.0)
        if item["confidence"] > 1:
            raise ValueError("claim confidence must not exceed 1")
        item["caveats"] = _text_list(item.get("caveats", []), "claim.caveats")
        item["evidence"] = validate_evidence(item.get("evidence"), "claim.evidence")
        if item.get("verification_status") != "not_independently_verified":
            raise ValueError("extracted claims must remain not_independently_verified")
        validate_chunk_index(item, "claim")

    rule_types = {"context", "setup", "entry", "exit", "risk", "filter", "execution"}
    rules = result.get("candidate_rules")
    if not isinstance(rules, list):
        raise ValueError("candidate_rules must be a list")
    for item in rules:
        if not isinstance(item, dict):
            raise ValueError("each candidate rule must be an object")
        item["name"] = _text(item.get("name"), "candidate_rule.name")
        item["statement"] = _text(item.get("statement"), "candidate_rule.statement")
        if item.get("rule_type") not in rule_types:
            raise ValueError("unsupported candidate rule type")
        item["conditions"] = _text_list(item.get("conditions", []), "candidate_rule.conditions")
        item["missing_details"] = _text_list(
            item.get("missing_details", []), "candidate_rule.missing_details"
        )
        item["confidence"] = _number(
            item.get("confidence"), "candidate_rule.confidence", minimum=0.0
        )
        if item["confidence"] > 1:
            raise ValueError("candidate rule confidence must not exceed 1")
        item["evidence"] = validate_evidence(item.get("evidence"), "candidate_rule.evidence")
        if item.get("execution_status") != "not_executable":
            raise ValueError("extracted candidate rules must remain not_executable")
        validate_chunk_index(item, "candidate_rule")

    uncertainties = result.get("uncertainties")
    if not isinstance(uncertainties, list):
        raise ValueError("uncertainties must be a list")
    for item in uncertainties:
        if not isinstance(item, dict):
            raise ValueError("each uncertainty must be an object")
        item["topic"] = _text(item.get("topic"), "uncertainty.topic")
        item["reason"] = _text(item.get("reason"), "uncertainty.reason")
        item["evidence"] = validate_evidence(
            item.get("evidence", []), "uncertainty.evidence", required=False
        )
        validate_chunk_index(item, "uncertainty")

    contradictions = result.get("contradictions")
    if not isinstance(contradictions, list):
        raise ValueError("contradictions must be a list")
    for item in contradictions:
        if not isinstance(item, dict):
            raise ValueError("each contradiction must be an object")
        a, b = item.get("claim_a_index"), item.get("claim_b_index")
        for value in (a, b):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("contradiction indices must be non-negative integers")
        if a == b or a >= len(claims) or b >= len(claims):
            raise ValueError("contradiction indices must reference two different extracted claims")
        chunk_index = validate_chunk_index(item, "contradiction")
        if (
            claims[a].get("chunk_index") != chunk_index
            or claims[b].get("chunk_index") != chunk_index
        ):
            raise ValueError("contradictions must reference claims from the same chunk")
        item["explanation"] = _text(item.get("explanation"), "contradiction.explanation")
        validate_chunk_index(item, "contradiction")

    result["created_at"] = _timestamp(result.get("created_at", utc_now_iso()), "created_at")
    _json_value(result, "extraction")
    return result
