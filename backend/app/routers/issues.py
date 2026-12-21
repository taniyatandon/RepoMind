from collections import OrderedDict
import hashlib
import math
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import String, cast
from sqlalchemy.orm import Session
from app.database import get_db
from app.authorization import get_owned_repository
from app.models.issue import Issue
from app.models.repository import Repository
from app.models.user import User
from app.schemas.issue import (
    DraftReplyResponse,
    DuplicateIssuesResponse,
    DuplicateMatch,
    IssueResponse,
    PaginatedIssuesResponse,
)
from app.services.code_intelligence_service import CodeIntelligenceService
from app.services.embedding_service import (
    EMBEDDING_DIM,
    HASH_EMBEDDING_MODEL,
    HASH_EMBEDDING_VERSION,
    EmbeddingService,
)
from app.services.rag_service import RAGService

from app.security import get_current_user

router = APIRouter(tags=["Issues"])

_ISSUE_EMBEDDING_CACHE: OrderedDict[tuple[str, str, str], list[float]] = OrderedDict()
_ISSUE_EMBEDDING_CACHE_MAX = 2048


def _escape_like_term(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _issue_has_exact_label(raw_labels: object, target_label: str) -> bool:
    if not isinstance(raw_labels, list):
        return False
    expected = target_label.strip().lower()
    for lbl in raw_labels:
        name = lbl.get("name") if isinstance(lbl, dict) else (lbl if isinstance(lbl, str) else None)
        if isinstance(name, str) and name.strip().lower() == expected:
            return True
    return False


async def _get_cached_local_issue_embedding(
    embedding_service: EmbeddingService, text: str
) -> list[float]:
    if embedding_service.provider != "local" or embedding_service.dimension != EMBEDDING_DIM:
        raise ValueError("Duplicate issue embeddings must stay pinned to 128D local embeddings.")
    normalized = embedding_service.normalize_text(text)
    digest = hashlib.sha256(normalized.encode("utf-8", errors="ignore")).hexdigest()
    key = (HASH_EMBEDDING_MODEL, HASH_EMBEDDING_VERSION, digest)
    cached = _ISSUE_EMBEDDING_CACHE.get(key)
    if cached is not None:
        _ISSUE_EMBEDDING_CACHE.move_to_end(key)
        return cached
    vec = await embedding_service.get_embedding(normalized)
    if len(vec) != EMBEDDING_DIM:
        raise ValueError(f"Expected {EMBEDDING_DIM}D local embedding, got {len(vec)}D.")
    _ISSUE_EMBEDDING_CACHE[key] = vec
    _ISSUE_EMBEDDING_CACHE.move_to_end(key)
    while len(_ISSUE_EMBEDDING_CACHE) > _ISSUE_EMBEDDING_CACHE_MAX:
        _ISSUE_EMBEDDING_CACHE.popitem(last=False)
    return vec


@router.get("/repositories/{repo_id}/issues", response_model=PaginatedIssuesResponse)
def get_repository_issues(
    repo_id: int,
    page: int = Query(1, ge=1, description="Page number starting from 1"),
    per_page: int = Query(10, ge=1, le=100, description="Items per page"),
    status_filter: str | None = Query(None, alias="status", description="Filter by status: open, closed, or all"),
    label: str | None = Query(None, description="Filter by label name"),
    title: str | None = Query(None, description="Search term for issue title"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # Verify repository exists
    get_owned_repository(db, repo_id, current_user.id)

    query = db.query(Issue).filter(Issue.repository_id == repo_id)

    # 1. Status Filter
    if status_filter and status_filter.lower() != "all":
        query = query.filter(Issue.state == status_filter.lower())

    # 2. Title Filter (case-insensitive substring match with SQL wildcard escaping)
    if title and title.strip():
        escaped_title = _escape_like_term(title.strip())
        query = query.filter(Issue.title.ilike(f"%{escaped_title}%", escape="\\"))

    offset = (page - 1) * per_page

    # 3. Exact Label Filter (escapes wildcards in SQL prefilter, then verifies exact label membership)
    clean_label = label.strip() if label else ""
    if clean_label:
        escaped_label = _escape_like_term(clean_label)
        candidate_issues = (
            query.filter(cast(Issue.labels, String).ilike(f"%{escaped_label}%", escape="\\"))
            .order_by(Issue.created_at.desc(), Issue.issue_number.desc())
            .all()
        )
        matched_issues = [iss for iss in candidate_issues if _issue_has_exact_label(iss.labels, clean_label)]
        total = len(matched_issues)
        total_pages = math.ceil(total / per_page) if total > 0 else 1
        issues = matched_issues[offset : offset + per_page]
    else:
        total = query.count()
        total_pages = math.ceil(total / per_page) if total > 0 else 1
        issues = (
            query.order_by(Issue.created_at.desc(), Issue.issue_number.desc())
            .offset(offset)
            .limit(per_page)
            .all()
        )

    # Repository-wide open / closed issue counts for accurate telemetry
    total_open = db.query(Issue).filter(Issue.repository_id == repo_id, Issue.state == "open").count()
    total_closed = db.query(Issue).filter(Issue.repository_id == repo_id, Issue.state == "closed").count()

    return PaginatedIssuesResponse(
        items=[IssueResponse.model_validate(i) for i in issues],
        total=total,
        page=page,
        per_page=per_page,
        total_pages=total_pages,
        total_open=total_open,
        total_closed=total_closed,
    )

@router.get("/repositories/{repo_id}/labels", response_model=list[str])
def get_repository_labels(
    repo_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    get_owned_repository(db, repo_id, current_user.id)

    # Aggregate distinct labels from issues
    issues = db.query(Issue.labels).filter(Issue.repository_id == repo_id).all()
    label_names = set()
    for row in issues:
        raw_labels = row[0]
        if isinstance(raw_labels, list):
            for l in raw_labels:
                if isinstance(l, dict) and "name" in l:
                    label_names.add(l["name"])
                elif isinstance(l, str):
                    label_names.add(l)

    return sorted(list(label_names))

@router.get("/issues/{issue_id}", response_model=IssueResponse)
def get_issue(
    issue_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    issue = db.query(Issue).join(Repository).filter(
        Issue.id == issue_id, Repository.user_id == current_user.id
    ).first()
    if not issue:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Issue with ID {issue_id} not found",
        )
    return IssueResponse.model_validate(issue)

@router.get("/repositories/{repo_id}/issues/by-number/{issue_number}", response_model=IssueResponse)
def get_issue_by_number(
    repo_id: int,
    issue_number: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    issue = (
        db.query(Issue)
        .join(Repository, Issue.repository_id == Repository.id)
        .filter(Issue.repository_id == repo_id, Issue.issue_number == issue_number, Repository.user_id == current_user.id)
        .first()
    )
    if not issue:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Issue #{issue_number} not found in repository",
        )
    return IssueResponse.model_validate(issue)


@router.get("/issues/{issue_id}/duplicates", response_model=DuplicateIssuesResponse)
async def get_duplicate_candidates(
    issue_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    issue = (
        db.query(Issue)
        .join(Repository, Issue.repository_id == Repository.id)
        .filter(Issue.id == issue_id, Repository.user_id == current_user.id)
        .first()
    )
    if not issue:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Issue with ID {issue_id} not found")

    other_issues = (
        db.query(Issue)
        .filter(Issue.repository_id == issue.repository_id, Issue.id != issue.id)
        .all()
    )
    if not other_issues:
        return DuplicateIssuesResponse(issue_id=issue.id, issue_number=issue.issue_number, candidates=[])

    # Pin duplicate similarity explicitly to deterministic 128D local hash vectors
    # so enabling Qdrant/MiniLM 384D for `code` does not trigger slow per-issue ONNX scans.
    embedding_service = EmbeddingService(provider="local")
    if embedding_service.dimension != EMBEDDING_DIM:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Duplicate detection requires 128D local embedding compatibility.",
        )

    issue_emb = await _get_cached_local_issue_embedding(
        embedding_service, f"{issue.title} {issue.body or ''}"
    )
    if len(issue_emb) != EMBEDDING_DIM:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Issue embedding failed 128D compatibility check.",
        )

    scored = []
    for other in other_issues:
        cand_emb = await _get_cached_local_issue_embedding(
            embedding_service, f"{other.title} {other.body or ''}"
        )
        if not embedding_service.is_compatible_metadata(
            stored_provider="local",
            stored_model=HASH_EMBEDDING_MODEL,
            stored_dim=len(cand_emb),
            stored_version=HASH_EMBEDDING_VERSION,
            stored_vector=cand_emb,
        ):
            continue
        sim = embedding_service.cosine_similarity(issue_emb, cand_emb)
        if sim >= 0.25:
            scored.append((sim, other))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_candidates = [other for _, other in scored[:3]]

    rag_service = RAGService()
    llm_comparisons = await rag_service.compare_duplicates(db, issue, top_candidates)
    comp_map = {c.get("candidate_issue_number"): c for c in llm_comparisons if isinstance(c, dict)}

    results = []
    for sim, cand in scored[:3]:
        comp = comp_map.get(cand.issue_number, {})
        results.append(
            DuplicateMatch(
                issue_id=cand.id,
                issue_number=cand.issue_number,
                title=cand.title,
                html_url=cand.html_url,
                similarity_score=round(sim, 3),
                is_duplicate=bool(comp.get("is_duplicate", False)),
                explanation=comp.get("explanation", f"Semantic similarity score {round(sim, 2)} with overlapping topics."),
            )
        )

    return DuplicateIssuesResponse(issue_id=issue.id, issue_number=issue.issue_number, candidates=results)

@router.get("/issues/{issue_id}/draft-reply", response_model=DraftReplyResponse)
async def generate_draft_reply_endpoint(
    issue_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    issue = (
        db.query(Issue)
        .join(Repository, Issue.repository_id == Repository.id)
        .filter(Issue.id == issue_id, Repository.user_id == current_user.id)
        .first()
    )
    if not issue:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Issue with ID {issue_id} not found")

    code_intel = CodeIntelligenceService()
    result = await code_intel.generate_draft_reply(db, issue, user_id=current_user.id)
    return DraftReplyResponse(
        issue_id=result["issue_id"],
        issue_number=result["issue_number"],
        draft_reply=result["draft_reply"],
        is_draft=True,
        referenced_files=result.get("referenced_files", []),
        provider=result.get("provider", "ollama"),
        model=result.get("model", "llama3.2"),
    )
