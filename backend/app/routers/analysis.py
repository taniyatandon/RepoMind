import asyncio
import uuid
from datetime import datetime, timedelta, timezone
import logging
from typing import Any
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from sqlalchemy import update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker
from app.database import SessionLocal, get_db
from app.authorization import get_owned_repository
from app.models.action_recommendation import ActionRecommendation
from app.models.batch_triage_job import BatchTriageJob
from app.models.code_index_status import CodeIndexStatus
from app.models.issue import Issue
from app.models.issue_analysis import IssueAnalysis
from app.models.repository import Repository
from app.models.user import User
from app.schemas.issue_analysis import (
    ActionRecommendationResponse,
    IssueAnalysisResponse,
)
from app.security import get_current_user
from app.services.llm_service import LLMServiceError
from app.services.triage_service import TriageService

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Issue Intelligence & Debugging"])

STALE_BATCH_TRIAGE_MINUTES = 15
_ACTIVE_BATCH_TRIAGE_JOB_IDS: set[int] = set()


def _normalized_utc(value):
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _serialize_batch_triage_job(job: BatchTriageJob) -> dict[str, Any]:
    return {
        "job_id": job.id,
        "repository_id": job.repository_id,
        "status": job.status,
        "total_candidates": job.total_candidates,
        "processed": job.processed,
        "total_analyzed": job.total_analyzed,
        "skipped_count": job.skipped_count,
        "failed_count": job.failed_count,
        "started_at": _normalized_utc(job.started_at).isoformat() if job.started_at else None,
        "completed_at": _normalized_utc(job.completed_at).isoformat() if job.completed_at else None,
        "message": job.message or "",
        "error": job.error,
    }


def _reclaim_stale_batch_triage_jobs(db: Session, repo_id: int) -> None:
    """Marks abandoned running BatchTriageJob rows older than timeout as failed without touching live in-process tasks."""
    now = datetime.now(timezone.utc)
    stale_cutoff = now - timedelta(minutes=STALE_BATCH_TRIAGE_MINUTES)
    running_rows = (
        db.query(BatchTriageJob)
        .filter(
            BatchTriageJob.repository_id == repo_id,
            BatchTriageJob.status == "running",
        )
        .all()
    )
    recovered = False
    for row in running_rows:
        if row.id in _ACTIVE_BATCH_TRIAGE_JOB_IDS:
            continue
        last_seen = _normalized_utc(row.heartbeat_at) or _normalized_utc(row.started_at)
        if last_seen is not None and last_seen < stale_cutoff:
            row.status = "failed"
            row.error = "Recovered stale in-progress batch triage job after timeout."
            row.completed_at = now
            row.message = f"Batch triage failed after exceeding timeout ({row.total_analyzed} completed before interruption)."
            recovered = True
    if recovered:
        db.commit()

@router.post("/issues/{issue_id}/diagnose", response_model=IssueAnalysisResponse)
async def diagnose_single_issue(
    issue_id: int,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    trace_id = (
        request.headers.get("X-Request-ID")
        or request.headers.get("X-Trace-ID")
        or f"trace_{uuid.uuid4().hex[:16]}"
    )
    response.headers["X-Trace-ID"] = trace_id

    issue = db.query(Issue).join(Repository).filter(
        Issue.id == issue_id, Repository.user_id == current_user.id
    ).first()
    if not issue:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Issue with ID {issue_id} not found",
            headers={"X-Trace-ID": trace_id},
        )

    try:
        triage_service = TriageService()
        analysis = await triage_service.diagnose_issue(issue, db, trace_id=trace_id)
    except LLMServiceError as llm_err:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"AI Intelligence unavailable: {str(llm_err)}",
            headers={"X-Trace-ID": trace_id},
        )
    except Exception as err:
        db.rollback()
        raise err

    recs = (
        db.query(ActionRecommendation)
        .filter(ActionRecommendation.issue_id == issue.id)
        .order_by(ActionRecommendation.id.asc())
        .all()
    )

    resp = IssueAnalysisResponse.model_validate(analysis)
    resp.recommendations = [ActionRecommendationResponse.model_validate(r) for r in recs]
    return resp

@router.get("/issues/{issue_id}/analysis", response_model=IssueAnalysisResponse)
async def get_issue_analysis(
    issue_id: int,
    response: Response,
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

    analysis = (
        db.query(IssueAnalysis).filter(IssueAnalysis.issue_id == issue.id).first()
    )
    if not analysis:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No triage analysis found for issue {issue_id}. Run POST /api/issues/{issue_id}/diagnose to generate one.",
        )

    if getattr(analysis, "trace_id", None):
        response.headers["X-Trace-ID"] = analysis.trace_id

    recs = (
        db.query(ActionRecommendation)
        .filter(ActionRecommendation.issue_id == issue.id)
        .order_by(ActionRecommendation.id.asc())
        .all()
    )

    resp = IssueAnalysisResponse.model_validate(analysis)
    resp.recommendations = [ActionRecommendationResponse.model_validate(r) for r in recs]
    return resp


def _needs_triage(
    issue: Issue,
    analysis: IssueAnalysis | None,
    current_index_state: str,
    current_indexed_at: Any,
    force: bool = False,
) -> bool:
    if force or not analysis:
        return True
    if analysis.model_version != TriageService.MODEL_VERSION:
        return True
    if analysis.repository_index_status != current_index_state:
        return True
    if _normalized_utc(analysis.repository_indexed_at) != _normalized_utc(current_indexed_at):
        return True
    if analysis.source_content_digest != TriageService.issue_content_digest(issue.title, issue.body):
        return True
    return False


async def _run_background_batch_triage(
    job_id: int,
    repo_id: int,
    repo_full_name: str,
    issue_ids: list[int],
    skipped_count: int,
    *,
    force: bool = False,
    bind: Any | None = None,
) -> None:
    session_factory = (
        sessionmaker(autocommit=False, autoflush=False, bind=bind)
        if bind is not None
        else SessionLocal
    )
    db = session_factory()
    triage_service = TriageService()
    analyzed = 0
    errors = 0
    skipped = skipped_count
    try:
        job_rec = db.query(BatchTriageJob).filter(BatchTriageJob.id == job_id).first()
        if not job_rec or job_rec.status != "running":
            return

        index_status = (
            db.query(CodeIndexStatus)
            .filter(CodeIndexStatus.repository_id == repo_id)
            .first()
        )
        current_index_state = index_status.status if index_status else "not_indexed"
        current_indexed_at = index_status.last_indexed_at if index_status else None

        for idx, issue_id in enumerate(issue_ids, 1):
            job_rec = db.query(BatchTriageJob).filter(BatchTriageJob.id == job_id).first()
            if not job_rec or job_rec.status != "running":
                return

            issue = db.query(Issue).filter(Issue.id == issue_id).first()
            if not issue:
                job_rec.processed = idx
                job_rec.heartbeat_at = datetime.now(timezone.utc)
                db.commit()
                continue

            if not force:
                existing_analysis = (
                    db.query(IssueAnalysis).filter(IssueAnalysis.issue_id == issue.id).first()
                )
                if not _needs_triage(
                    issue,
                    existing_analysis,
                    current_index_state,
                    current_indexed_at,
                    force=False,
                ):
                    skipped += 1
                    job_rec.processed = idx
                    job_rec.skipped_count = skipped
                    job_rec.heartbeat_at = datetime.now(timezone.utc)
                    db.commit()
                    continue

            try:
                await triage_service.diagnose_issue(issue, db)
                analyzed += 1
            except Exception as err:
                logger.error(f"Background triage failed for issue #{issue.issue_number} ({issue.id}): {err}")
                db.rollback()
                errors += 1

            now_utc = datetime.now(timezone.utc)
            db.execute(
                update(BatchTriageJob)
                .where(
                    BatchTriageJob.id == job_id,
                    BatchTriageJob.status == "running",
                )
                .values(
                    processed=idx,
                    total_analyzed=analyzed,
                    skipped_count=skipped,
                    failed_count=errors,
                    heartbeat_at=now_utc,
                )
            )
            db.commit()

        done_utc = datetime.now(timezone.utc)
        done_msg = (
            f"Successfully analyzed {analyzed} issues for repository '{repo_full_name}'"
            + (f" ({skipped} already up-to-date)" if skipped else "")
            + (f" ({errors} issues failed)" if errors else "")
        )
        db.execute(
            update(BatchTriageJob)
            .where(
                BatchTriageJob.id == job_id,
                BatchTriageJob.status == "running",
            )
            .values(
                status="completed",
                total_analyzed=analyzed,
                skipped_count=skipped,
                failed_count=errors,
                heartbeat_at=done_utc,
                completed_at=done_utc,
                message=done_msg,
            )
        )
        db.commit()
    except Exception as exc:
        logger.exception(f"Unexpected error in background batch triage for repo {repo_id}: {exc}")
        db.rollback()
        fail_utc = datetime.now(timezone.utc)
        db.execute(
            update(BatchTriageJob)
            .where(
                BatchTriageJob.id == job_id,
                BatchTriageJob.status == "running",
            )
            .values(
                status="failed",
                error=str(exc),
                total_analyzed=analyzed,
                skipped_count=skipped,
                failed_count=errors,
                heartbeat_at=fail_utc,
                completed_at=fail_utc,
                message=f"Batch triage failed: {str(exc)}",
            )
        )
        db.commit()
    finally:
        _ACTIVE_BATCH_TRIAGE_JOB_IDS.discard(job_id)
        db.close()


@router.get("/repositories/{repo_id}/triage-status")
def get_batch_triage_status(
    repo_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    get_owned_repository(db, repo_id, current_user.id)
    _reclaim_stale_batch_triage_jobs(db, repo_id)
    job = (
        db.query(BatchTriageJob)
        .filter(BatchTriageJob.repository_id == repo_id)
        .order_by(BatchTriageJob.id.desc())
        .first()
    )
    if not job:
        return {
            "repository_id": repo_id,
            "status": "idle",
            "total_candidates": 0,
            "processed": 0,
            "total_analyzed": 0,
            "skipped_count": 0,
            "failed_count": 0,
            "message": "No batch triage job running.",
        }
    return _serialize_batch_triage_job(job)


@router.post("/repositories/{repo_id}/triage-all")
async def triage_all_repository_issues(
    repo_id: int,
    response: Response,
    background: bool = Query(False, description="Run batch triage asynchronously in the background"),
    limit: int = Query(10, ge=1, le=50, description="Maximum issues per synchronous batch"),
    only_unanalyzed: bool = Query(True, description="Skip issues whose analysis is already up-to-date"),
    force: bool = Query(False, description="Re-analyze even if an up-to-date analysis already exists"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    repo = get_owned_repository(db, repo_id, current_user.id)

    issues = (
        db.query(Issue)
        .filter(Issue.repository_id == repo_id)
        .order_by(Issue.created_at.desc(), Issue.issue_number.desc())
        .all()
    )
    index_status = db.query(CodeIndexStatus).filter(
        CodeIndexStatus.repository_id == repo_id
    ).first()
    current_index_state = index_status.status if index_status else "not_indexed"
    current_indexed_at = index_status.last_indexed_at if index_status else None

    existing_analyses = {
        a.issue_id: a
        for a in db.query(IssueAnalysis)
        .join(Issue, IssueAnalysis.issue_id == Issue.id)
        .filter(Issue.repository_id == repo_id)
        .all()
    }

    if only_unanalyzed and not force:
        target_issues = [
            iss for iss in issues
            if _needs_triage(iss, existing_analyses.get(iss.id), current_index_state, current_indexed_at, force=False)
        ]
        skipped_count = len(issues) - len(target_issues)
    else:
        target_issues = issues
        skipped_count = 0

    if background:
        _reclaim_stale_batch_triage_jobs(db, repo_id)
        active_job = (
            db.query(BatchTriageJob)
            .filter(
                BatchTriageJob.repository_id == repo_id,
                BatchTriageJob.status == "running",
            )
            .first()
        )
        if active_job:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Batch triage is already running for '{repo.full_name}'.",
            )

        target_ids = [iss.id for iss in target_issues]
        now_utc = datetime.now(timezone.utc)
        job_rec = BatchTriageJob(
            repository_id=repo_id,
            status="completed" if not target_ids else "running",
            total_candidates=len(target_ids),
            processed=0,
            total_analyzed=0,
            skipped_count=skipped_count,
            failed_count=0,
            target_issue_ids=target_ids,
            started_at=now_utc,
            heartbeat_at=now_utc,
            completed_at=now_utc if not target_ids else None,
            message=(
                f"All {skipped_count} issues for '{repo.full_name}' already have up-to-date analyses."
                if not target_ids
                else f"Started background triage for {len(target_ids)} issues in '{repo.full_name}'."
            ),
        )
        db.add(job_rec)
        try:
            db.commit()
            db.refresh(job_rec)
        except IntegrityError:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Batch triage is already running for '{repo.full_name}'.",
            )

        payload = _serialize_batch_triage_job(job_rec)
        if not target_ids:
            return payload

        _ACTIVE_BATCH_TRIAGE_JOB_IDS.add(job_rec.id)
        response.status_code = status.HTTP_202_ACCEPTED
        try:
            asyncio.create_task(
                _run_background_batch_triage(
                    job_rec.id,
                    repo_id,
                    repo.full_name,
                    target_ids,
                    skipped_count,
                    force=force,
                    bind=db.get_bind(),
                )
            )
        except Exception:
            _ACTIVE_BATCH_TRIAGE_JOB_IDS.discard(job_rec.id)
            raise
        return payload

    batch_issues = target_issues[:limit]
    remaining_pending = max(0, len(target_issues) - len(batch_issues))
    triage_service = TriageService()

    count = 0
    errors = 0
    for issue in batch_issues:
        try:
            await triage_service.diagnose_issue(issue, db)
            count += 1
        except Exception as err:
            logger.error(f"Failed to triage issue #{issue.issue_number} ({issue.id}): {err}")
            db.rollback()
            errors += 1

    parts = [f"Successfully analyzed and triaged {count} issues for repository '{repo.full_name}'"]
    if skipped_count:
        parts.append(f"({skipped_count} skipped as up-to-date)")
    if remaining_pending:
        parts.append(f"({remaining_pending} remaining)")
    if errors:
        parts.append(f"({errors} issues failed)")

    return {
        "status": "completed",
        "message": " ".join(parts),
        "total_analyzed": count,
        "skipped_count": skipped_count,
        "failed_count": errors,
        "remaining_pending": remaining_pending,
    }
