from datetime import datetime, timezone
import pytest
from app.models.issue_analysis import IssueAnalysis
from app.schemas.issue_analysis import IssueAnalysisResponse


def test_historical_record_with_null_provenance():
    """Historical record in database with field_provenance = None serializes cleanly to {}."""
    analysis = IssueAnalysis(
        id=42,
        issue_id=101,
        category="bug",
        priority="P2_MEDIUM",
        confidence=0.88,
        model_version="repomind-triage-v1.4",
        triage_source="ai_langgraph",
        field_provenance=None,
        analyzed_at=datetime.now(timezone.utc),
    )
    resp = IssueAnalysisResponse.model_validate(analysis)
    assert resp.field_provenance == {}
    assert resp.triage_source == "ai_langgraph"
    assert resp.category == "bug"


def test_new_record_with_populated_provenance():
    """New record with populated provenance dictionary preserves all field-level mappings."""
    prov = {
        "category": "ai_validated",
        "priority": "ai_validated",
        "priority_rationale": "ai_validated",
        "root_cause": "ai_validated",
        "recommended_solution": "ai_validated",
    }
    analysis = IssueAnalysis(
        id=43,
        issue_id=102,
        category="bug",
        priority="P1_HIGH",
        confidence=0.95,
        model_version="repomind-langgraph-v2.1.2",
        triage_source="ai_langgraph",
        field_provenance=prov,
        analyzed_at=datetime.now(timezone.utc),
    )
    resp = IssueAnalysisResponse.model_validate(analysis)
    assert resp.field_provenance == prov
    assert resp.field_provenance["category"] == "ai_validated"
    assert resp.triage_source == "ai_langgraph"


def test_missing_provenance_field_dict_instantiation():
    """Missing field_provenance defaults cleanly to empty dict without mutable shared state."""
    resp1 = IssueAnalysisResponse(
        id=44,
        issue_id=103,
        category="feature_request",
        priority="P3_LOW",
        confidence=0.9,
        model_version="repomind-langgraph-v2.1.2",
        analyzed_at=datetime.now(timezone.utc),
    )
    assert resp1.field_provenance == {}

    # Mutate to verify no shared mutable default
    resp1.field_provenance["test"] = "val"

    resp2 = IssueAnalysisResponse(
        id=45,
        issue_id=104,
        category="feature_request",
        priority="P3_LOW",
        confidence=0.9,
        model_version="repomind-langgraph-v2.1.2",
        analyzed_at=datetime.now(timezone.utc),
    )
    assert resp2.field_provenance == {}


def test_null_triage_source_handled_gracefully():
    """Historical or uninitialized record with triage_source = None serializes as None without error."""
    analysis = IssueAnalysis(
        id=46,
        issue_id=105,
        category="documentation",
        priority="P3_LOW",
        confidence=0.75,
        model_version="repomind-legacy",
        triage_source=None,
        field_provenance=None,
        analyzed_at=datetime.now(timezone.utc),
    )
    resp = IssueAnalysisResponse.model_validate(analysis)
    assert resp.triage_source is None
    assert resp.field_provenance == {}


def test_existing_response_serialization_json():
    """IssueAnalysisResponse converts cleanly to dict and JSON."""
    resp = IssueAnalysisResponse(
        id=47,
        issue_id=106,
        category="question",
        priority="P3_LOW",
        confidence=0.8,
        model_version="repomind-langgraph-v2.1.2",
        triage_source="partial_fallback",
        field_provenance={"category": "ai_validated", "root_cause": "deterministic_fallback"},
        analyzed_at=datetime.now(timezone.utc),
    )
    dumped = resp.model_dump()
    assert dumped["field_provenance"]["category"] == "ai_validated"
    assert dumped["field_provenance"]["root_cause"] == "deterministic_fallback"
    assert dumped["triage_source"] == "partial_fallback"

    json_str = resp.model_dump_json()
    assert '"ai_validated"' in json_str
    assert '"deterministic_fallback"' in json_str
