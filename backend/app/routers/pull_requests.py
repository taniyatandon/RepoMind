import asyncio
import logging
import math
import re
import uuid
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from sqlalchemy.orm import Session, sessionmaker
from app.database import SessionLocal, get_db
from app.authorization import get_owned_repository
from app.models.commit import Commit
from app.models.code_diff import CodeDiff
from app.models.issue import Issue
from app.models.pull_request import PullRequest
from app.models.pull_request_analysis import PullRequestAnalysis
from app.models.repository import Repository
from app.models.user import User
from app.schemas.code_diff import (
    CodeDiffResponse,
    CommitResponse,
    PullRequestChangesResponse,
    ResolvedIssueSummary,
)
from app.schemas.pull_request import PaginatedPullRequestsResponse, PullRequestResponse
from app.schemas.pull_request_analysis import (
    PullRequestAnalysisJobStatus,
    PullRequestAnalysisResponse,
)
from app.security import get_current_user
from app.services.github_client import (
    GitHubAPIError,
    GitHubNotFoundError,
    GitHubRateLimitError,
)
from app.services.ingestion_service import IngestionService
from app.services.llm_service import LLMServiceError
from app.services.pr_analysis_service import (
    PRAnalysisConflictError,
    PRAnalysisEmptyError,
    PRAnalysisService,
)

router = APIRouter(tags=["Pull Requests"])
logger = logging.getLogger(__name__)
_ORIGINAL_SESSION_LOCAL = SessionLocal


def _norm_utc(val: datetime | None) -> datetime | None:
    if val is None:
        return None
    if val.tzinfo is None:
        return val.replace(tzinfo=timezone.utc)
    return val.astimezone(timezone.utc)


def _pr_needs_diff_sync(pr: PullRequest, commits: list[Commit], diffs: list[CodeDiff]) -> bool:
    if len(commits) == 0 or len(diffs) == 0:
        return True
    if pr.diff_sync_status in ("partial", "failed", "stale"):
        return True
    synced_at = _norm_utc(pr.diffs_synced_at)
    updated_at = _norm_utc(pr.updated_at)
    if synced_at is not None and updated_at is not None and updated_at > synced_at:
        return True
    return False

def extract_resolved_issues(db: Session, pr: PullRequest, commits: list[Commit]) -> list[ResolvedIssueSummary]:
    texts = [pr.title or "", pr.body or ""]
    for c in commits:
        if c.message:
            texts.append(c.message)
    combined = " ".join(texts)

    pattern = r"(?:fix(?:es|ed)?|close[sd]?|resolve[sd]?)\s+#(\d+)"
    raw_nums = re.findall(pattern, combined, re.IGNORECASE)

    if not raw_nums and pr.title:
        raw_nums.extend(re.findall(r"#(\d+)", pr.title))

    issue_numbers = []
    for num_str in raw_nums:
        try:
            n = int(num_str)
            if n not in issue_numbers and n != pr.pr_number:
                issue_numbers.append(n)
        except ValueError:
            pass

    resolved_summaries: list[ResolvedIssueSummary] = []
    if issue_numbers:
        matching_issues = (
            db.query(Issue)
            .filter(
                Issue.repository_id == pr.repository_id,
                Issue.issue_number.in_(issue_numbers),
            )
            .all()
        )
        found_nums = set()
        for iss in matching_issues:
            found_nums.add(iss.issue_number)
            resolved_summaries.append(
                ResolvedIssueSummary(
                    id=iss.id,
                    issue_number=iss.issue_number,
                    title=iss.title,
                    state=iss.state,
                    html_url=iss.html_url,
                )
            )

        repo_url = pr.repository.html_url if pr.repository else "https://github.com"
        for n in issue_numbers:
            if n not in found_nums:
                resolved_summaries.append(
                    ResolvedIssueSummary(
                        id=0,
                        issue_number=n,
                        title=f"GitHub Issue #{n}",
                        state="referenced",
                        html_url=f"{repo_url}/issues/{n}",
                    )
                )

    return resolved_summaries

@router.get("/repositories/{repo_id}/pulls", response_model=PaginatedPullRequestsResponse)
def get_repository_pull_requests(
    repo_id: int,
    page: int = Query(1, ge=1, description="Page number starting from 1"),
    per_page: int = Query(10, ge=1, le=100, description="Items per page"),
    status_filter: str | None = Query(None, alias="status", description="Filter by status: open, closed, merged, or all"),
    title: str | None = Query(None, description="Search term for PR title"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    get_owned_repository(db, repo_id, current_user.id)

    query = db.query(PullRequest).filter(PullRequest.repository_id == repo_id)

    # Status filter
    if status_filter and status_filter.lower() != "all":
        st = status_filter.lower()
        if st == "merged":
            query = query.filter(PullRequest.is_merged.is_(True))
        elif st == "closed":
            query = query.filter(PullRequest.state == "closed", PullRequest.is_merged.is_(False))
        elif st == "open":
            query = query.filter(PullRequest.state == "open")

    # Title filter
    if title and title.strip():
        query = query.filter(PullRequest.title.ilike(f"%{title.strip()}%"))

    total = query.count()
    total_pages = math.ceil(total / per_page) if total > 0 else 1

    offset = (page - 1) * per_page
    prs = (
        query.order_by(PullRequest.created_at.desc(), PullRequest.pr_number.desc())
        .offset(offset)
        .limit(per_page)
        .all()
    )

    return PaginatedPullRequestsResponse(
        items=[PullRequestResponse.model_validate(p) for p in prs],
        total=total,
        page=page,
        per_page=per_page,
        total_pages=total_pages,
    )

@router.get("/pulls/{pr_id}", response_model=PullRequestResponse)
def get_pull_request(
    pr_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    pr = db.query(PullRequest).join(Repository).filter(
        PullRequest.id == pr_id, Repository.user_id == current_user.id
    ).first()
    if not pr:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Pull Request with ID {pr_id} not found",
        )
    return PullRequestResponse.model_validate(pr)

@router.get("/pulls/{pr_id}/commits", response_model=list[CommitResponse])
def get_pull_request_commits(
    pr_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    pr = db.query(PullRequest).join(Repository).filter(
        PullRequest.id == pr_id, Repository.user_id == current_user.id
    ).first()
    if not pr:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Pull Request with ID {pr_id} not found",
        )
    commits = (
        db.query(Commit)
        .filter(Commit.pull_request_id == pr_id)
        .order_by(Commit.committed_at.asc(), Commit.id.asc())
        .all()
    )
    return [CommitResponse.model_validate(c) for c in commits]

@router.get("/pulls/{pr_id}/diffs", response_model=list[CodeDiffResponse])
def get_pull_request_diffs(
    pr_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    pr = db.query(PullRequest).join(Repository).filter(
        PullRequest.id == pr_id, Repository.user_id == current_user.id
    ).first()
    if not pr:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Pull Request with ID {pr_id} not found",
        )
    diffs = (
        db.query(CodeDiff)
        .filter(CodeDiff.pull_request_id == pr_id)
        .order_by(CodeDiff.filename.asc())
        .all()
    )
    return [CodeDiffResponse.model_validate(d) for d in diffs]

@router.get("/pulls/{pr_id}/changes", response_model=PullRequestChangesResponse)
async def get_pull_request_changes(
    pr_id: int,
    auto_sync: bool = Query(True, description="Fetch from GitHub if not yet cached"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    pr = db.query(PullRequest).join(Repository).filter(
        PullRequest.id == pr_id, Repository.user_id == current_user.id
    ).first()
    if not pr:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Pull Request with ID {pr_id} not found",
        )

    commits = (
        db.query(Commit)
        .filter(Commit.pull_request_id == pr_id)
        .order_by(Commit.committed_at.asc(), Commit.id.asc())
        .all()
    )
    diffs = (
        db.query(CodeDiff)
        .filter(CodeDiff.pull_request_id == pr_id)
        .order_by(CodeDiff.filename.asc())
        .all()
    )

    if _pr_needs_diff_sync(pr, commits, diffs) and auto_sync and pr.repository:
        try:
            ingestion_service = IngestionService()
            await ingestion_service.ingest_pull_request_diffs(db, pr.repository, pr)
            db.refresh(pr)
            commits = (
                db.query(Commit)
                .filter(Commit.pull_request_id == pr_id)
                .order_by(Commit.committed_at.asc(), Commit.id.asc())
                .all()
            )
            diffs = (
                db.query(CodeDiff)
                .filter(CodeDiff.pull_request_id == pr_id)
                .order_by(CodeDiff.filename.asc())
                .all()
            )
        except Exception as sync_err:
            db.rollback()
            logger.warning(f"Auto-sync diffs failed for PR #{pr.pr_number}: {sync_err}")

    total_additions = sum(d.additions for d in diffs)
    total_deletions = sum(d.deletions for d in diffs)
    resolved_issues = extract_resolved_issues(db, pr, commits)

    return PullRequestChangesResponse(
        pr_id=pr.id,
        pr_number=pr.pr_number,
        total_commits=len(commits),
        total_files_changed=len(diffs),
        total_additions=total_additions,
        total_deletions=total_deletions,
        diff_sync_status=pr.diff_sync_status,
        diffs_synced_at=pr.diffs_synced_at,
        diff_sync_error=pr.diff_sync_error,
        resolved_issues=resolved_issues,
        commits=[CommitResponse.model_validate(c) for c in commits],
        files=[CodeDiffResponse.model_validate(d) for d in diffs],
    )

@router.post("/pulls/{pr_id}/sync-diffs", response_model=PullRequestChangesResponse)
async def sync_pull_request_diffs(
    pr_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    pr = db.query(PullRequest).join(Repository).filter(
        PullRequest.id == pr_id, Repository.user_id == current_user.id
    ).first()
    if not pr:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Pull Request with ID {pr_id} not found",
        )
    if not pr.repository:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Repository associated with PR not found",
        )

    ingestion_service = IngestionService()
    try:
        await ingestion_service.ingest_pull_request_diffs(
            db, pr.repository, pr, raise_on_error=True
        )
    except GitHubRateLimitError as err:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=err.message) from err
    except GitHubNotFoundError as err:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=err.message) from err
    except GitHubAPIError as err:
        http_code = err.status_code if 400 <= err.status_code < 600 else status.HTTP_502_BAD_GATEWAY
        raise HTTPException(status_code=http_code, detail=err.message) from err
    except Exception as err:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to synchronize PR diffs from GitHub: {err}",
        ) from err

    commits = (
        db.query(Commit)
        .filter(Commit.pull_request_id == pr_id)
        .order_by(Commit.committed_at.asc(), Commit.id.asc())
        .all()
    )
    diffs = (
        db.query(CodeDiff)
        .filter(CodeDiff.pull_request_id == pr_id)
        .order_by(CodeDiff.filename.asc())
        .all()
    )

    total_additions = sum(d.additions for d in diffs)
    total_deletions = sum(d.deletions for d in diffs)
    resolved_issues = extract_resolved_issues(db, pr, commits)

    return PullRequestChangesResponse(
        pr_id=pr.id,
        pr_number=pr.pr_number,
        total_commits=len(commits),
        total_files_changed=len(diffs),
        total_additions=total_additions,
        total_deletions=total_deletions,
        diff_sync_status=pr.diff_sync_status,
        diffs_synced_at=pr.diffs_synced_at,
        diff_sync_error=pr.diff_sync_error,
        resolved_issues=resolved_issues,
        commits=[CommitResponse.model_validate(c) for c in commits],
        files=[CodeDiffResponse.model_validate(d) for d in diffs],
    )


async def _run_background_pr_analysis(
    pr_id: int, digest: str, trace_id: str, bind=None
) -> None:
    session_factory = (
        SessionLocal
        if (SessionLocal is not _ORIGINAL_SESSION_LOCAL or bind is None)
        else sessionmaker(autocommit=False, autoflush=False, bind=bind)
    )
    db = session_factory()
    try:
        pr = db.query(PullRequest).filter(PullRequest.id == pr_id).first()
        record = (
            db.query(PullRequestAnalysis)
            .filter(PullRequestAnalysis.pull_request_id == pr_id)
            .first()
        )
        if not pr or not record:
            return
        commits = (
            db.query(Commit)
            .filter(Commit.pull_request_id == pr_id)
            .order_by(Commit.committed_at.asc(), Commit.id.asc())
            .all()
        )
        diffs = (
            db.query(CodeDiff)
            .filter(CodeDiff.pull_request_id == pr_id)
            .order_by(CodeDiff.filename.asc())
            .all()
        )
        service = PRAnalysisService()
        await service.execute_locked_analysis(db, record, pr, commits, diffs, digest, trace_id)
    except Exception as exc:
        logger.warning("Background PR diff analysis failed for pr_id=%s: %s", pr_id, exc)
    finally:
        db.close()


@router.get("/pulls/{pr_id}/analysis", response_model=PullRequestAnalysisResponse)
def get_pull_request_analysis(
    pr_id: int,
    response: Response,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Strictly read-only retrieval of stored PR diff analysis. Never invokes Gemini or GitHub."""
    pr = (
        db.query(PullRequest)
        .join(Repository)
        .filter(PullRequest.id == pr_id, Repository.user_id == current_user.id)
        .first()
    )
    if not pr:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Pull Request with ID {pr_id} not found",
        )

    analysis = (
        db.query(PullRequestAnalysis)
        .filter(PullRequestAnalysis.pull_request_id == pr.id)
        .first()
    )
    if not analysis or analysis.analyzed_at is None or analysis.summary is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No AI diff analysis found for pull request #{pr.pr_number}. Run POST /api/pulls/{pr_id}/analyze to generate one.",
        )

    if analysis.trace_id:
        response.headers["X-Trace-ID"] = analysis.trace_id

    resp = PullRequestAnalysisResponse.model_validate(analysis)
    resp.cached = True
    return resp


@router.get("/pulls/{pr_id}/analysis-status", response_model=PullRequestAnalysisJobStatus)
def get_pull_request_analysis_status(
    pr_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Returns database-backed PR diff analysis execution status."""
    pr = (
        db.query(PullRequest)
        .join(Repository)
        .filter(PullRequest.id == pr_id, Repository.user_id == current_user.id)
        .first()
    )
    if not pr:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Pull Request with ID {pr_id} not found",
        )

    analysis = (
        db.query(PullRequestAnalysis)
        .filter(PullRequestAnalysis.pull_request_id == pr.id)
        .first()
    )
    if not analysis:
        return PullRequestAnalysisJobStatus(
            pull_request_id=pr.id,
            status="idle",
            message="No PR diff analysis has been requested yet.",
        )

    msg = None
    if analysis.status == "running":
        msg = f"Analyzing diffs for PR #{pr.pr_number}..."
    elif analysis.status == "completed":
        msg = f"PR #{pr.pr_number} analysis completed."
    elif analysis.status == "failed":
        msg = analysis.error_message or f"PR #{pr.pr_number} analysis failed."

    return PullRequestAnalysisJobStatus(
        pull_request_id=pr.id,
        status=analysis.status,
        message=msg,
        error_message=analysis.error_message,
        started_at=analysis.started_at,
        completed_at=analysis.completed_at,
        analyzed_at=analysis.analyzed_at,
    )


@router.post(
    "/pulls/{pr_id}/analyze",
    response_model=PullRequestAnalysisResponse | PullRequestAnalysisJobStatus,
)
async def analyze_pull_request_diffs(
    pr_id: int,
    request: Request,
    response: Response,
    force: bool = Query(False, description="Force fresh LLM diff review even if digest matches"),
    background: bool = Query(False, description="Run analysis asynchronously in the background"),
    auto_sync: bool = Query(True, description="Sync PR diffs from GitHub first if none are stored"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    trace_id = (
        request.headers.get("X-Request-ID")
        or request.headers.get("X-Trace-ID")
        or f"trace_{uuid.uuid4().hex[:16]}"
    )
    response.headers["X-Trace-ID"] = trace_id

    pr = (
        db.query(PullRequest)
        .join(Repository)
        .filter(PullRequest.id == pr_id, Repository.user_id == current_user.id)
        .first()
    )
    if not pr:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Pull Request with ID {pr_id} not found",
            headers={"X-Trace-ID": trace_id},
        )

    commits = (
        db.query(Commit)
        .filter(Commit.pull_request_id == pr_id)
        .order_by(Commit.committed_at.asc(), Commit.id.asc())
        .all()
    )
    diffs = (
        db.query(CodeDiff)
        .filter(CodeDiff.pull_request_id == pr_id)
        .order_by(CodeDiff.filename.asc())
        .all()
    )

    if _pr_needs_diff_sync(pr, commits, diffs) and auto_sync and pr.repository:
        ingestion_service = IngestionService()
        try:
            await ingestion_service.ingest_pull_request_diffs(
                db, pr.repository, pr, raise_on_error=True
            )
            db.refresh(pr)
        except GitHubRateLimitError as err:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=err.message) from err
        except GitHubNotFoundError as err:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=err.message) from err
        except GitHubAPIError as err:
            http_code = err.status_code if 400 <= err.status_code < 600 else status.HTTP_502_BAD_GATEWAY
            raise HTTPException(status_code=http_code, detail=err.message) from err
        except Exception as err:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Failed to synchronize PR diffs from GitHub: {err}",
            ) from err

        commits = (
            db.query(Commit)
            .filter(Commit.pull_request_id == pr_id)
            .order_by(Commit.committed_at.asc(), Commit.id.asc())
            .all()
        )
        diffs = (
            db.query(CodeDiff)
            .filter(CodeDiff.pull_request_id == pr_id)
            .order_by(CodeDiff.filename.asc())
            .all()
        )

    if len(diffs) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No changed files or diff patches available to analyze for this pull request. Sync diffs first.",
            headers={"X-Trace-ID": trace_id},
        )
    if pr.diff_sync_status in ("partial", "failed"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Pull request #{pr.pr_number} diff synchronization is incomplete "
                f"({pr.diff_sync_status}). Retry diff sync before running AI analysis."
            ),
            headers={"X-Trace-ID": trace_id},
        )

    if not force:
        cached_row, digest = PRAnalysisService.get_cached_if_fresh(db, pr, commits, diffs)
        if cached_row is not None:
            if cached_row.trace_id:
                response.headers["X-Trace-ID"] = cached_row.trace_id
            resp = PullRequestAnalysisResponse.model_validate(cached_row)
            resp.cached = True
            return resp
    else:
        _, digest = PRAnalysisService.get_cached_if_fresh(db, pr, commits, diffs)

    try:
        locked_record = PRAnalysisService.claim_analysis_lock(db, pr.id)
    except PRAnalysisConflictError as err:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(err),
            headers={"X-Trace-ID": trace_id},
        ) from err

    if background:
        response.status_code = status.HTTP_202_ACCEPTED
        asyncio.create_task(
            _run_background_pr_analysis(pr.id, digest, trace_id, bind=db.get_bind())
        )
        return PullRequestAnalysisJobStatus(
            pull_request_id=pr.id,
            status="running",
            message=f"Started background AI diff review for PR #{pr.pr_number}.",
            started_at=locked_record.started_at,
        )

    service = PRAnalysisService()
    try:
        completed = await service.execute_locked_analysis(
            db, locked_record, pr, commits, diffs, digest, trace_id
        )
    except PRAnalysisEmptyError as empty_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(empty_err),
            headers={"X-Trace-ID": trace_id},
        ) from empty_err
    except LLMServiceError as llm_err:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"AI Intelligence unavailable: {str(llm_err)}",
            headers={"X-Trace-ID": trace_id},
        ) from llm_err

    resp = PullRequestAnalysisResponse.model_validate(completed)
    resp.cached = False
    return resp
