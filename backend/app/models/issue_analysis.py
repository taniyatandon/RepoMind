from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import relationship
from app.database import Base

class IssueAnalysis(Base):
    __tablename__ = "issue_analyses"

    id = Column(Integer, primary_key=True, index=True)
    issue_id = Column(
        Integer,
        ForeignKey("issues.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    category = Column(String(50), nullable=False, index=True)  # bug, feature_request, improvement, question, documentation
    priority = Column(String(20), nullable=False, index=True)  # P0_CRITICAL, P1_HIGH, P2_MEDIUM, P3_LOW
    confidence = Column(Float, nullable=False, default=0.85)
    model_version = Column(String(50), nullable=False, default="repomind-triage-v1.4-evidence")
    triage_source = Column(String(50), nullable=True, default="ai_langgraph")
    field_provenance = Column(
        JSON().with_variant(JSONB, "postgresql"),
        nullable=True,
        default=dict,
    )
    
    # LLM Provider Telemetry & Traceability
    trace_id = Column(String(64), nullable=True, index=True)
    llm_provider = Column(String(50), nullable=True)
    llm_model = Column(String(100), nullable=True)
    provider_failover = Column(Boolean, default=False, nullable=False)
    fallback_used = Column(Boolean, default=False, nullable=False)
    execution_status = Column(String(50), nullable=True, default="ai_generated")
    provider_info = Column(
        JSON().with_variant(JSONB, "postgresql"),
        nullable=True,
        default=dict,
    )
    
    # Debugging & Diagnosis fields
    root_cause_hypothesis = Column(Text, nullable=True)
    error_type = Column(String(100), nullable=True)
    stack_trace_detected = Column(Boolean, default=False, nullable=False)
    reproduction_steps_detected = Column(Boolean, default=False, nullable=False)
    extracted_stack_trace = Column(Text, nullable=True)
    affected_components = Column(
        JSON().with_variant(JSONB, "postgresql"),
        nullable=False,
        default=list,
    )
    issue_facts = Column(JSON().with_variant(JSONB, "postgresql"), nullable=False, default=list)
    repository_evidence = Column(JSON().with_variant(JSONB, "postgresql"), nullable=False, default=list)
    assumptions = Column(JSON().with_variant(JSONB, "postgresql"), nullable=False, default=list)
    priority_rationale = Column(Text, nullable=True)
    repository_index_status = Column(String(30), nullable=True)
    repository_indexed_at = Column(DateTime(timezone=True), nullable=True)
    source_content_digest = Column(String(64), nullable=True)

    # Code Fix & Solution fields
    fix_target_file = Column(String(255), nullable=True)
    proposed_code_patch = Column(Text, nullable=True)
    verification_test_code = Column(Text, nullable=True)
    patch_explanation = Column(Text, nullable=True)

    analyzed_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    issue = relationship("Issue", backref="analysis")

    @property
    def implementation_steps(self) -> list[str]:
        if not self.patch_explanation:
            return []
        import re
        steps = []
        in_steps = False
        for line in self.patch_explanation.splitlines():
            clean = line.strip()
            if not clean:
                continue
            if any(h in clean.lower() for h in ("implementation step", "steps:", "steps to", "plan:", "action items:")):
                in_steps = True
                continue
            if in_steps and clean.startswith("###"):
                break
            if in_steps and (re.match(r"^\d+[.)]\s+", clean) or clean.startswith(("- ", "* "))):
                step_text = re.sub(r"^\d+[.)]\s+|^[-*]\s+", "", clean).strip()
                if step_text:
                    steps.append(step_text)

        # Fallback: if no explicit steps header was detected, collect top-level numbered items
        if not steps:
            for line in self.patch_explanation.splitlines():
                clean = line.strip()
                if re.match(r"^\d+[.)]\s+", clean):
                    step_text = re.sub(r"^\d+[.)]\s+", "", clean).strip()
                    if step_text:
                        steps.append(step_text)

        return steps

    @property
    def solution_summary(self) -> str | None:
        if not self.patch_explanation:
            return None
        import re
        m = re.search(r"###\s*(?:Design & Rationale|Summary|Rationale|Overview|Solution)[:\n]\s*([\s\S]*?)(?:###|$)", self.patch_explanation, re.IGNORECASE)
        if m:
            clean = m.group(1).strip()
            if clean:
                return clean
        lines = []
        for line in self.patch_explanation.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("###") or re.match(r"^\\d+[\\.\\)]\\s+|^[-*]\\s+", stripped):
                continue
            lines.append(stripped)
        if lines:
            return " ".join(lines)
        return self.patch_explanation

    @property
    def reporter_claims(self) -> list[dict]:
        claims = []
        for fact in (self.issue_facts or []):
            if isinstance(fact, dict):
                claims.append(fact)
            elif isinstance(fact, str):
                claims.append({"kind": "reporter_claim", "label": "Reported Claim", "value": fact})
        return claims

    @property
    def repository_facts(self) -> list[dict]:
        facts = []
        for ev in (self.repository_evidence or []):
            if isinstance(ev, dict):
                start = ev.get("start_line", 1)
                end = ev.get("end_line", 1)
                file_path = ev.get("file_path", "unknown")
                citation = f"{file_path}:L{start}-L{end}"
                facts.append({
                    "citation": citation,
                    "file_path": file_path,
                    "lines": f"L{start}-L{end}",
                    "snippet": ev.get("snippet", "")[:400],
                    "matched_terms": ev.get("matched_terms", []),
                    "commit_sha": ev.get("commit_sha"),
                })
        return facts

    @property
    def ai_hypotheses(self) -> list[str]:
        hypotheses = []
        if self.root_cause_hypothesis:
            import re
            for sentence in re.split(r"(?<=[.!?])\s+", self.root_cause_hypothesis):
                if any(w in sentence.lower() for w in ("hypothesis", "suspected", "unverified", "likely", "suggests", "potential")):
                    hypotheses.append(sentence.strip())
        if not hypotheses and self.root_cause_hypothesis:
            hypotheses.append(self.root_cause_hypothesis[:300])
        return hypotheses

    @property
    def unknowns(self) -> list[str]:
        unknown_items = []
        for item in (self.assumptions or []):
            if isinstance(item, str):
                unknown_items.append(item)
            elif isinstance(item, dict) and "value" in item:
                unknown_items.append(item["value"])
        return unknown_items
