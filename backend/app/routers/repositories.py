from datetime import datetime, timedelta, timezone
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Response, status
import logging
import uuid
from sqlalchemy import func
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from app.config import settings
from app.database import get_db
from app.authorization import get_owned_repository
from app.models.code_chunk import CodeChunk
from app.models.code_index_status import CodeIndexStatus
from app.models.ingestion_job import IngestionJob
from app.models.issue import Issue
from app.models.pull_request import PullRequest
from app.models.repository import Repository
from app.models.user import User
from app.schemas.repository import RepoCreate, RepoIngestAccepted, RepoResponse
from app.schemas.search import CodeIndexStatusResponse
from app.security import get_current_user
from app.services.code_indexing_service import (
    CodeIndexingConflictError,
    CodeIndexingService,
    run_background_indexing,
)
from app.services.ingestion_service import IngestionService
from app.services.vector_store.outbox_service import (
    enqueue_repo_delete,
    run_background_drain_once,
    schedule_outbox_drain,
)

router = APIRouter(prefix="/repositories", tags=["Repositories"])
logger = logging.getLogger(__name__)
STALE_JOB_MINUTES = 15


def _get_active_or_recover_stale_job(db: Session, repository_name: str, user_id: int) -> IngestionJob | None:
    """Return an active non-stale job, or mark stale jobs (>15m) failed so the repo is never locked."""
    active_jobs = (
        db.query(IngestionJob)
        .filter(
            func.lower(IngestionJob.repository_name) == repository_name.lower(),
            IngestionJob.user_id == user_id,
            IngestionJob.status.in_(["pending", "running"]),
        )
        .order_by(IngestionJob.id.desc())
        .all()
    )
    if not active_jobs:
        return None

    now_utc = datetime.now(timezone.utc)
    cutoff = now_utc - timedelta(minutes=STALE_JOB_MINUTES)
    live_job: IngestionJob | None = None
    recovered_any = False
    for job in active_jobs:
        started = job.started_at
        if started and started.tzinfo is None:
            started = started.replace(tzinfo=timezone.utc)
        if started and started < cutoff:
            job.status = "failed"
            job.error_message = "Timed out after exceeding active job window. Please retry synchronization."
            job.completed_at = now_utc
            recovered_any = True
        elif live_job is None:
            live_job = job

    if recovered_any:
        db.commit()
    return live_job


@router.post("", response_model=RepoIngestAccepted, status_code=status.HTTP_202_ACCEPTED)
def add_repository(
    repo_in: RepoCreate,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    normalized_name = repo_in.repo_url_or_name

    # Check for already running / pending job (recovering stale orphaned jobs)
    active_job = _get_active_or_recover_stale_job(db, normalized_name, current_user.id)
    if active_job:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"An ingestion job is already active for '{normalized_name}'.",
        )

    # A repository may be added independently by multiple accounts (case-insensitive check).
    existing_repo = (
        db.query(Repository)
        .filter(
            func.lower(Repository.full_name) == normalized_name.lower(),
            Repository.user_id == current_user.id,
        )
        .first()
    )
    if existing_repo:
        stored_count = db.query(Issue).filter(Issue.repository_id == existing_repo.id).count()
        last_job = (
            db.query(IngestionJob)
            .filter(
                func.lower(IngestionJob.repository_name) == normalized_name.lower(),
                IngestionJob.user_id == current_user.id,
            )
            .order_by(IngestionJob.id.desc())
            .first()
        )
        # If the repository failed during initial sync and has no data, allow re-ingestion
        if existing_repo.last_synced_at is None and stored_count == 0 and last_job and last_job.status == "failed":
            job = IngestionJob(
                repository_id=existing_repo.id,
                repository_name=normalized_name,
                user_id=current_user.id,
                status="pending",
            )
            db.add(job)
            db.commit()
            db.refresh(job)

            ingestion_service = IngestionService()
            background_tasks.add_task(ingestion_service.run_ingestion_job, job.id, auto_index_code=True)

            return RepoIngestAccepted(
                message=f"Ingestion job for '{normalized_name}' created.",
                job_id=job.id,
                status="pending",
                repository_name=normalized_name,
            )

        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Repository '{normalized_name}' has already been added.",
        )

    # Create ingestion job in pending status
    job = IngestionJob(
        repository_name=normalized_name,
        user_id=current_user.id,
        status="pending",
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    # Launch background task (automatically schedules source code indexing on new import)
    ingestion_service = IngestionService()
    background_tasks.add_task(ingestion_service.run_ingestion_job, job.id, auto_index_code=True)

    return RepoIngestAccepted(
        message=f"Ingestion job for '{normalized_name}' created.",
        job_id=job.id,
        status="pending",
        repository_name=normalized_name,
    )

def _build_repo_responses(repos: list[Repository], db: Session) -> list[RepoResponse]:
    if not repos:
        return []
    repo_ids = [r.id for r in repos]

    # Batch aggregated issue counts
    issue_counts_raw = (
        db.query(Issue.repository_id, Issue.state, func.count(Issue.id))
        .filter(Issue.repository_id.in_(repo_ids))
        .group_by(Issue.repository_id, Issue.state)
        .all()
    )
    issue_map: dict[int, dict[str, int]] = {rid: {"open": 0, "closed": 0, "total": 0} for rid in repo_ids}
    for rid, state, cnt in issue_counts_raw:
        st = (state or "open").lower()
        if st == "closed":
            issue_map[rid]["closed"] += cnt
        else:
            issue_map[rid]["open"] += cnt
        issue_map[rid]["total"] += cnt

    # Batch aggregated PR counts
    pr_counts_raw = (
        db.query(PullRequest.repository_id, PullRequest.state, PullRequest.is_merged, func.count(PullRequest.id))
        .filter(PullRequest.repository_id.in_(repo_ids))
        .group_by(PullRequest.repository_id, PullRequest.state, PullRequest.is_merged)
        .all()
    )
    pr_map: dict[int, dict[str, int]] = {
        rid: {"open": 0, "merged": 0, "closed": 0, "total": 0} for rid in repo_ids
    }
    for rid, state, is_merged, cnt in pr_counts_raw:
        if is_merged:
            pr_map[rid]["merged"] += cnt
        elif (state or "").lower() == "closed":
            pr_map[rid]["closed"] += cnt
        else:
            pr_map[rid]["open"] += cnt
        pr_map[rid]["total"] += cnt

    # Batch index status
    status_records = (
        db.query(CodeIndexStatus)
        .filter(CodeIndexStatus.repository_id.in_(repo_ids))
        .all()
    )
    idx_map: dict[int, CodeIndexStatus] = {st.repository_id: st for st in status_records}

    results = []
    for repo in repos:
        repo_data = RepoResponse.model_validate(repo)
        im = issue_map.get(repo.id, {"open": 0, "closed": 0, "total": 0})
        pm = pr_map.get(repo.id, {"open": 0, "merged": 0, "closed": 0, "total": 0})
        idx = idx_map.get(repo.id)

        repo_data.stored_issues_count = im["total"]
        repo_data.stored_open_issues_count = im["open"]
        repo_data.stored_closed_issues_count = im["closed"]
        repo_data.stored_prs_count = pm["total"]
        repo_data.stored_open_prs_count = pm["open"]
        repo_data.stored_merged_prs_count = pm["merged"]
        repo_data.stored_closed_prs_count = pm["closed"]
        repo_data.indexing_status = idx.status if idx else "not_indexed"
        repo_data.indexed_chunks = idx.indexed_chunks if idx else 0
        repo_data.indexing_total_files = idx.total_files if idx else 0
        repo_data.indexing_error = idx.error_message if idx else None
        repo_data.last_indexed_at = idx.last_indexed_at if idx else None
        results.append(repo_data)
    return results

@router.get("", response_model=list[RepoResponse])
def list_repositories(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    repos = db.query(Repository).filter(Repository.user_id == current_user.id).order_by(Repository.created_at.desc()).all()
    return _build_repo_responses(repos, db)

@router.get("/{repo_id}", response_model=RepoResponse)
def get_repository(
    repo_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    repo = get_owned_repository(db, repo_id, current_user.id)
    responses = _build_repo_responses([repo], db)
    return responses[0]

@router.delete("/{repo_id}", status_code=status.HTTP_200_OK)
def delete_repository(
    repo_id: int,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    repo = get_owned_repository(db, repo_id, current_user.id)
    repository_name = repo.full_name
    deleted_repo_id = repo.id
    deleted_repo_gen = getattr(repo, "vector_generation", None) or str(uuid.uuid4())
    try:
        # Retain job history while deleting repository-owned records.
        db.query(IngestionJob).filter(IngestionJob.repository_id == repo.id).update(
            {"repository_id": None},
            synchronize_session=False,
        )
        # Enqueue tombstone + DELETE_REPO outbox inside the same atomic transaction (Condition S2).
        enqueue_repo_delete(
            db,
            repository_id=deleted_repo_id,
            repo_generation=deleted_repo_gen,
        )
        # Fast bulk deletion of code_chunks to prevent hydrating tens of thousands of objects into Python memory
        db.query(CodeChunk).filter(CodeChunk.repository_id == repo.id).delete(
            synchronize_session=False,
        )
        db.delete(repo)
        db.commit()
    except SQLAlchemyError as error:
        db.rollback()
        logger.exception("Failed to delete repository %s", repo_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete repository due to a database error.",
        ) from error

    if settings.QDRANT_ENABLED and settings.VECTOR_SYNC_ENABLED:
        if background_tasks is not None:
            background_tasks.add_task(run_background_drain_once)
        else:
            schedule_outbox_drain()

    return {"message": f"Repository '{repository_name}' deleted successfully."}

@router.post("/{repo_id}/sync", response_model=RepoIngestAccepted, status_code=status.HTTP_202_ACCEPTED)
def sync_repository(
    repo_id: int,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    repo = get_owned_repository(db, repo_id, current_user.id)

    # Check for active job (recovering stale orphaned jobs)
    active_job = _get_active_or_recover_stale_job(db, repo.full_name, current_user.id)
    if active_job:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"A sync job is already active for '{repo.full_name}'.",
        )

    job = IngestionJob(
        repository_id=repo.id,
        user_id=current_user.id,
        repository_name=repo.full_name,
        status="pending",
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    ingestion_service = IngestionService()
    background_tasks.add_task(ingestion_service.run_ingestion_job, job.id, auto_index_code=False)

    return RepoIngestAccepted(
        message=f"Sync job for '{repo.full_name}' started.",
        job_id=job.id,
        status="pending",
        repository_name=repo.full_name,
    )

@router.get("/{repo_id}/indexing-status", response_model=CodeIndexStatusResponse)
def get_indexing_status(
    repo_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    repo = get_owned_repository(db, repo_id, current_user.id)
    indexing_service = CodeIndexingService()
    status_rec = indexing_service.get_or_create_status(db, repo.id)
    return CodeIndexStatusResponse.model_validate(status_rec)

@router.post("/{repo_id}/index-code", response_model=CodeIndexStatusResponse)
async def index_repository_code(
    repo_id: int,
    response: Response,
    background_tasks: BackgroundTasks,
    background: bool = Query(False, description="Queue code indexing asynchronously in the background"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    repo = get_owned_repository(db, repo_id, current_user.id)
    indexing_service = CodeIndexingService()
    if background:
        status_rec, enqueued = indexing_service.enqueue_repository_indexing(
            db,
            repo.id,
            allow_reindex=True,
        )
        if not enqueued:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Code indexing is already queued or in progress for '{repo.full_name}'.",
            )
        response.status_code = status.HTTP_202_ACCEPTED
        background_tasks.add_task(
            run_background_indexing,
            repo.id,
            bind=db.get_bind(),
            github_token=settings.GITHUB_TOKEN,
            from_queued_pending=True,
        )
        return CodeIndexStatusResponse.model_validate(status_rec)

    try:
        result_status = await indexing_service.index_repository_code(db, repo)
    except CodeIndexingConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    return CodeIndexStatusResponse.model_validate(result_status)
