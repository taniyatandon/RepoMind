import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import inspect as py_inspect
import logging
from typing import Any
from sqlalchemy import func, or_
from sqlalchemy.orm import Session
from app.config import settings
from app.database import SessionLocal
from app.models.architecture import ArchitectureSnapshot
from app.models.batch_triage_job import BatchTriageJob
from app.models.code_index_status import CodeIndexStatus
from app.models.ingestion_job import IngestionJob
from app.models.issue import Issue
from app.models.pull_request import PullRequest
from app.models.pull_request_analysis import PullRequestAnalysis
from app.models.repository import Repository
from app.models.commit import Commit
from app.models.code_diff import CodeDiff
from app.services.github_client import (
    GitHubAPIError,
    GitHubClient,
    GitHubNotFoundError,
    GitHubRateLimitError,
)

logger = logging.getLogger(__name__)
PR_ENRICHMENT_CONCURRENCY = 4
ARCH_CODE_INDEX_WAIT_TIMEOUT_SECONDS = 90.0


@asynccontextmanager
async def _github_client_session(client: Any):
    """Enter GitHubClient.session() when using a real client; no-op for mocks/fakes."""
    session_method = getattr(client, "session", None)
    if getattr(session_method, "__func__", None) is GitHubClient.session:
        async with session_method():
            yield
        return
    yield

def parse_iso_datetime(dt_str: str | None) -> datetime | None:
    if not dt_str:
        return None
    try:
        # Replace 'Z' with UTC offset
        return datetime.fromisoformat(dt_str.replace("Z", "+00:00"))
    except Exception:
        return None


def recover_interrupted_jobs(db: Session) -> dict[str, int]:
    """
    Transition orphaned in-progress IngestionJob, CodeIndexStatus, PullRequestAnalysis,
    ArchitectureSnapshot, and BatchTriageJob records to 'failed' on backend startup so
    interrupted background tasks never permanently lock repositories while active local
    tasks and completed results are preserved.
    """
    from app.routers.analysis import _ACTIVE_BATCH_TRIAGE_JOB_IDS
    from app.services.architecture.snapshot_service import (
        _IN_PROGRESS_REPOS as _IN_PROGRESS_ARCH_REPOS,
    )
    from app.services.code_indexing_service import _BACKGROUND_INDEX_TASKS

    now_utc = datetime.now(timezone.utc)
    interrupted_jobs = (
        db.query(IngestionJob)
        .filter(IngestionJob.status.in_(["pending", "running"]))
        .all()
    )
    for job in interrupted_jobs:
        job.status = "failed"
        job.error_message = "Interrupted by server restart. Please retry synchronization."
        job.completed_at = now_utc

    index_candidates = (
        db.query(CodeIndexStatus)
        .filter(CodeIndexStatus.status.in_(["pending", "indexing"]))
        .all()
    )
    interrupted_indexes: list[CodeIndexStatus] = []
    for idx_status in index_candidates:
        active_task = _BACKGROUND_INDEX_TASKS.get(idx_status.repository_id)
        if active_task is not None and not active_task.done():
            continue
        idx_status.status = "failed"
        idx_status.error_message = "Interrupted by server restart. Please retry code indexing."
        interrupted_indexes.append(idx_status)

    interrupted_pr_analyses = (
        db.query(PullRequestAnalysis)
        .filter(PullRequestAnalysis.status.in_(["pending", "running"]))
        .all()
    )
    for pr_analysis in interrupted_pr_analyses:
        pr_analysis.status = "failed"
        pr_analysis.error_message = "Interrupted by server restart. Please retry PR analysis."
        pr_analysis.completed_at = now_utc

    arch_candidates = (
        db.query(ArchitectureSnapshot)
        .filter(ArchitectureSnapshot.status.in_(["pending", "analyzing"]))
        .all()
    )
    interrupted_arch_snapshots: list[ArchitectureSnapshot] = []
    for arch_snap in arch_candidates:
        if arch_snap.repository_id in _IN_PROGRESS_ARCH_REPOS:
            continue
        arch_snap.status = "failed"
        arch_snap.error_message = "Interrupted by server restart. Please retry architecture analysis."
        arch_snap.completed_at = now_utc
        cov = dict(arch_snap.coverage_summary or {})
        prev_prog = dict(cov.get("progress") or {})
        cov["progress"] = {
            "stage": "failed",
            "message": arch_snap.error_message,
            "files_total": int(prev_prog.get("files_total") or 0),
            "files_completed": int(prev_prog.get("files_completed") or 0),
            "cache_hits": int(prev_prog.get("cache_hits") or 0),
            "files_to_download": int(prev_prog.get("files_to_download") or 0),
            "updated_at": now_utc.isoformat(),
        }
        arch_snap.coverage_summary = cov
        interrupted_arch_snapshots.append(arch_snap)

    triage_candidates = (
        db.query(BatchTriageJob)
        .filter(BatchTriageJob.status == "running")
        .all()
    )
    interrupted_triage_jobs: list[BatchTriageJob] = []
    for triage_job in triage_candidates:
        if triage_job.id in _ACTIVE_BATCH_TRIAGE_JOB_IDS:
            continue
        triage_job.status = "failed"
        triage_job.error = "Interrupted by server restart. Please retry batch triage."
        triage_job.completed_at = now_utc
        triage_job.heartbeat_at = now_utc
        triage_job.message = (
            f"Batch triage interrupted by server restart after completing {triage_job.total_analyzed} issue(s)."
        )
        interrupted_triage_jobs.append(triage_job)

    if (
        interrupted_jobs
        or interrupted_indexes
        or interrupted_pr_analyses
        or interrupted_arch_snapshots
        or interrupted_triage_jobs
    ):
        db.commit()
        logger.warning(
            "Recovered %d interrupted ingestion job(s), %d interrupted indexing job(s), "
            "%d interrupted PR analysis job(s), %d interrupted architecture snapshot(s), "
            "and %d interrupted batch triage job(s) after startup.",
            len(interrupted_jobs),
            len(interrupted_indexes),
            len(interrupted_pr_analyses),
            len(interrupted_arch_snapshots),
            len(interrupted_triage_jobs),
        )
    return {
        "ingestion_jobs_recovered": len(interrupted_jobs),
        "index_jobs_recovered": len(interrupted_indexes),
        "pr_analyses_recovered": len(interrupted_pr_analyses),
        "architecture_snapshots_recovered": len(interrupted_arch_snapshots),
        "batch_triage_jobs_recovered": len(interrupted_triage_jobs),
    }

class IngestionService:
    def __init__(self, github_client: GitHubClient | None = None):
        self.github_client = github_client or GitHubClient()

    async def run_ingestion_job(self, job_id: int, auto_index_code: bool = False):
        """
        Background task to run repository and issue ingestion.
        Uses its own database session to avoid thread/async issues.
        When `auto_index_code=True` (initial repository import), marks CodeIndexStatus
        as 'pending' upon repository creation and dispatches non-blocking background
        source code indexing once metadata and issues/PRs are saved.
        """
        db: Session = SessionLocal()
        code_index_enqueued = False
        code_index_dispatched = False
        repo_id_for_cleanup: int | None = None
        try:
            job = db.query(IngestionJob).filter(IngestionJob.id == job_id).first()
            if not job:
                logger.error(f"Ingestion job {job_id} not found.")
                return

            # Mark as running
            job.status = "running"
            db.commit()

            repo_name = job.repository_name
            parts = repo_name.split("/")
            if len(parts) != 2:
                raise ValueError(f"Invalid repository full name format: {repo_name}")
            owner, repo = parts[0], parts[1]

            # 1. Fetch Repository Metadata, Issues/PRs, and initial PR diff enrichment
            # using a single shared httpx.AsyncClient session.
            async with _github_client_session(self.github_client):
                repo_data = await self.github_client.get_repository(owner, repo)

                # Insert or update repository record (case-insensitive / github_repo_id deduplication)
                repository = (
                    db.query(Repository)
                    .filter(
                        Repository.user_id == job.user_id,
                        or_(
                            Repository.github_repo_id == repo_data["id"],
                            func.lower(Repository.full_name) == repo_data["full_name"].lower(),
                        ),
                    )
                    .first()
                )
                now_utc = datetime.now(timezone.utc)
                if not repository:
                    repository = Repository(
                        user_id=job.user_id,
                        github_repo_id=repo_data["id"],
                        full_name=repo_data["full_name"],
                        name=repo_data["name"],
                        owner=repo_data["owner"]["login"],
                        description=repo_data.get("description"),
                        html_url=repo_data["html_url"],
                        language=repo_data.get("language"),
                        stargazers_count=repo_data.get("stargazers_count", 0),
                        forks_count=repo_data.get("forks_count", 0),
                        open_issues_count=repo_data.get("open_issues_count", 0),
                    )
                    db.add(repository)
                    db.flush()  # get repository.id
                else:
                    repository.full_name = repo_data["full_name"]
                    repository.name = repo_data["name"]
                    repository.owner = repo_data["owner"]["login"]
                    repository.description = repo_data.get("description")
                    repository.html_url = repo_data["html_url"]
                    repository.language = repo_data.get("language")
                    repository.stargazers_count = repo_data.get("stargazers_count", 0)
                    repository.forks_count = repo_data.get("forks_count", 0)
                    repository.open_issues_count = repo_data.get("open_issues_count", 0)

                # Link job to repository
                job.repository_id = repository.id
                db.commit()
                repo_id_for_cleanup = repository.id

                if auto_index_code:
                    from app.services.code_indexing_service import CodeIndexingService

                    indexing_service = CodeIndexingService(github_client=self.github_client)
                    _, code_index_enqueued = indexing_service.enqueue_repository_indexing(
                        db,
                        repository.id,
                        allow_reindex=False,
                    )

                # Fetch complete result sets concurrently before changing issue or PR records.
                # A failed GitHub page must not leave a partial import marked as successful.
                issues_task = asyncio.ensure_future(
                    self.github_client.get_issues(owner, repo, per_page=100)
                )
                prs_task = asyncio.ensure_future(
                    self.github_client.get_pull_requests(owner, repo, per_page=100)
                )
                try:
                    raw_issues, raw_prs = await asyncio.gather(issues_task, prs_task)
                except BaseException:
                    for pending_task in (issues_task, prs_task):
                        if not pending_task.done():
                            pending_task.cancel()
                    await asyncio.gather(issues_task, prs_task, return_exceptions=True)
                    raise

                # Upsert issues in batches so they are immediately accessible in the DB
                ingested_count = 0
                batch_size = 50
                existing_issues = {
                    issue.github_issue_id: issue
                    for issue in db.query(Issue)
                    .filter(Issue.repository_id == repository.id)
                    .all()
                }
                seen_issue_ids: set[int] = set()
                for item in raw_issues:
                    # Defensive guard: never allow pull request items into the issues table
                    if "pull_request" in item:
                        continue
                    github_issue_id = item.get("id")
                    if not github_issue_id or github_issue_id in seen_issue_ids:
                        continue
                    seen_issue_ids.add(github_issue_id)
                    existing_issue = existing_issues.get(github_issue_id)

                    # Format labels as list of dicts
                    labels_formatted = []
                    for label in item.get("labels", []):
                        if isinstance(label, dict):
                            labels_formatted.append({
                                "name": label.get("name"),
                                "color": label.get("color"),
                                "description": label.get("description"),
                            })
                        elif isinstance(label, str):
                            labels_formatted.append({"name": label, "color": "6e7681"})

                    author_login = item.get("user", {}).get("login") if item.get("user") else None
                    created_at = parse_iso_datetime(item.get("created_at")) or now_utc
                    updated_at = parse_iso_datetime(item.get("updated_at")) or now_utc
                    closed_at = parse_iso_datetime(item.get("closed_at"))

                    if existing_issue:
                        existing_issue.issue_number = item.get("number", existing_issue.issue_number)
                        existing_issue.title = item.get("title", "")
                        existing_issue.body = item.get("body")
                        existing_issue.state = item.get("state", "open")
                        existing_issue.author = author_login
                        existing_issue.labels = labels_formatted
                        existing_issue.comments_count = item.get("comments", 0)
                        existing_issue.html_url = item.get("html_url", "")
                        existing_issue.updated_at = updated_at
                        existing_issue.closed_at = closed_at
                    else:
                        new_issue = Issue(
                            repository_id=repository.id,
                            github_issue_id=github_issue_id,
                            issue_number=item.get("number", 0),
                            title=item.get("title", ""),
                            body=item.get("body"),
                            state=item.get("state", "open"),
                            author=author_login,
                            labels=labels_formatted,
                            comments_count=item.get("comments", 0),
                            html_url=item.get("html_url", ""),
                            created_at=created_at,
                            updated_at=updated_at,
                            closed_at=closed_at,
                        )
                        db.add(new_issue)
                        existing_issues[github_issue_id] = new_issue
                    ingested_count += 1

                    # Commit batch to DB and update job progress counter in real-time
                    if ingested_count % batch_size == 0:
                        job.total_issues_ingested = ingested_count
                        db.commit()

                # Final commit for remaining issues in batch
                job.total_issues_ingested = ingested_count
                db.commit()

                existing_prs = {
                    pr.github_pr_id: pr
                    for pr in db.query(PullRequest)
                    .filter(PullRequest.repository_id == repository.id)
                    .all()
                }
                seen_pr_ids: set[int] = set()
                for pr_item in raw_prs:
                    github_pr_id = pr_item.get("id")
                    if not github_pr_id or github_pr_id in seen_pr_ids:
                        continue
                    seen_pr_ids.add(github_pr_id)
                    existing_pr = existing_prs.get(github_pr_id)

                    pr_labels = []
                    for label in pr_item.get("labels", []):
                        if isinstance(label, dict):
                            pr_labels.append({
                                "name": label.get("name"),
                                "color": label.get("color"),
                                "description": label.get("description"),
                            })
                        elif isinstance(label, str):
                            pr_labels.append({"name": label, "color": "6e7681"})

                    pr_author = pr_item.get("user", {}).get("login") if pr_item.get("user") else None
                    pr_created_at = parse_iso_datetime(pr_item.get("created_at")) or now_utc
                    pr_updated_at = parse_iso_datetime(pr_item.get("updated_at")) or now_utc
                    pr_closed_at = parse_iso_datetime(pr_item.get("closed_at"))
                    pr_merged_at = parse_iso_datetime(pr_item.get("merged_at"))
                    is_merged = pr_merged_at is not None
                    pr_state = "merged" if is_merged else pr_item.get("state", "open")

                    if existing_pr:
                        prev_synced = existing_pr.diffs_synced_at
                        if prev_synced is not None and prev_synced.tzinfo is None:
                            prev_synced = prev_synced.replace(tzinfo=timezone.utc)
                        cmp_updated = pr_updated_at
                        if cmp_updated.tzinfo is None:
                            cmp_updated = cmp_updated.replace(tzinfo=timezone.utc)
                        if (
                            prev_synced is not None
                            and cmp_updated > prev_synced
                            and existing_pr.diff_sync_status == "complete"
                        ):
                            existing_pr.diff_sync_status = "stale"
                        existing_pr.pr_number = pr_item.get("number", existing_pr.pr_number)
                        existing_pr.title = pr_item.get("title", "")
                        existing_pr.body = pr_item.get("body")
                        existing_pr.state = pr_state
                        existing_pr.is_merged = is_merged
                        existing_pr.merged_at = pr_merged_at
                        existing_pr.author = pr_author
                        existing_pr.labels = pr_labels
                        existing_pr.html_url = pr_item.get("html_url", "")
                        existing_pr.diff_url = pr_item.get("diff_url")
                        existing_pr.updated_at = pr_updated_at
                        existing_pr.closed_at = pr_closed_at
                    else:
                        new_pr = PullRequest(
                            repository_id=repository.id,
                            github_pr_id=github_pr_id,
                            pr_number=pr_item.get("number", 0),
                            title=pr_item.get("title", ""),
                            body=pr_item.get("body"),
                            state=pr_state,
                            is_merged=is_merged,
                            merged_at=pr_merged_at,
                            author=pr_author,
                            labels=pr_labels,
                            html_url=pr_item.get("html_url", ""),
                            diff_url=pr_item.get("diff_url"),
                            created_at=pr_created_at,
                            updated_at=pr_updated_at,
                            closed_at=pr_closed_at,
                        )
                        db.add(new_pr)
                        existing_prs[github_pr_id] = new_pr
                db.commit()

                # Pre-enrich up to 3 most recent PRs with commits and file diffs
                recent_prs = (
                    db.query(PullRequest)
                    .filter(PullRequest.repository_id == repository.id)
                    .order_by(PullRequest.created_at.desc(), PullRequest.pr_number.desc())
                    .limit(3)
                    .all()
                )
                if recent_prs:
                    is_default_ingest_method = (
                        getattr(getattr(self, "ingest_pull_request_diffs", None), "__func__", None)
                        is _ORIGINAL_INGEST_PR_DIFFS
                    )
                    if is_default_ingest_method:
                        await self._pre_enrich_pull_requests(db, repository, recent_prs)
                    else:
                        for pr_obj in recent_prs:
                            try:
                                await self.ingest_pull_request_diffs(db, repository, pr_obj)
                            except Exception as diff_err:
                                logger.warning(f"Could not pre-enrich PR #{pr_obj.pr_number} with diffs: {diff_err}")

            # Reconcile repository open_issues_count with stored open issues (PRs excluded)
            actual_open_issues_count = sum(
                1 for iss in existing_issues.values() if (iss.state or "open").lower() != "closed"
            )
            repository.open_issues_count = actual_open_issues_count

            # Mark ingestion job as completed immediately so the dashboard and explorer update
            job.status = "completed"
            job.total_issues_ingested = ingested_count
            job.completed_at = datetime.now(timezone.utc)
            repository.last_synced_at = job.completed_at
            db.commit()
            logger.info(
                f"Ingestion job {job_id} completed successfully with {ingested_count} issues "
                f"({actual_open_issues_count} open) and {len(seen_pr_ids)} pull requests."
            )

            # Dispatch automatic source code indexing asynchronously in the background
            if code_index_enqueued:
                from app.services.code_indexing_service import (
                    run_background_indexing,
                    schedule_background_indexing,
                )

                token = getattr(self.github_client, "token", None) or settings.GITHUB_TOKEN
                scheduled_task = schedule_background_indexing(
                    repository.id,
                    bind=db.get_bind(),
                    github_token=token,
                    github_client=self.github_client,
                    from_queued_pending=True,
                )
                code_index_dispatched = scheduled_task is not None
                if code_index_dispatched:
                    # Yield immediately so background code indexing starts before RAG/snapshot hooks run
                    await asyncio.sleep(0)
                if not code_index_dispatched:
                    await run_background_indexing(
                        repository.id,
                        bind=db.get_bind(),
                        github_token=token,
                        github_client=self.github_client,
                        from_queued_pending=True,
                    )
                    code_index_dispatched = True

            # Background step: Index repository issues and PRs for RAG
            try:
                from app.services.rag_service import RAGService
                rag_service = RAGService()
                await rag_service.index_repository_issues_and_prs(db, repository)
            except Exception as rag_err:
                db.rollback()
                logger.warning(f"RAG indexing skipped/failed for {repository.full_name}: {rag_err}")

            # Release ingestion DB session before waiting on background indexing or running architecture snapshot
            arch_repo_id = repository.id
            arch_repo_name = repository.full_name
            arch_bind = db.get_bind()
            arch_token = getattr(self.github_client, "token", None) or settings.GITHUB_TOKEN
            arch_repo_meta = (
                {"default_branch": repo_data.get("default_branch")}
                if isinstance(repo_data, dict) and repo_data.get("default_branch")
                else None
            )
            db.close()
            db = None

            # Wait briefly (without cancelling on timeout) so architecture snapshot reuses freshly indexed code chunks
            if code_index_dispatched:
                try:
                    from app.services.code_indexing_service import wait_for_background_indexing

                    await wait_for_background_indexing(
                        arch_repo_id,
                        timeout=ARCH_CODE_INDEX_WAIT_TIMEOUT_SECONDS,
                    )
                except Exception as idx_wait_err:
                    logger.warning(
                        "Background code indexing wait ended with warning for %s: %s",
                        arch_repo_name,
                        idx_wait_err,
                    )

            # Optional non-blocking Architecture Intelligence snapshot refresh (uses isolated sessions)
            try:
                from app.services.architecture.snapshot_service import refresh_after_sync_if_enabled

                sig = py_inspect.signature(refresh_after_sync_if_enabled)
                accepts_varkw = any(
                    p.kind == py_inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
                arch_kwargs: dict[str, Any] = {"github_token": arch_token}
                if accepts_varkw or "bind" in sig.parameters:
                    arch_kwargs["bind"] = arch_bind
                if accepts_varkw or "repo_meta_override" in sig.parameters:
                    arch_kwargs["repo_meta_override"] = arch_repo_meta
                await refresh_after_sync_if_enabled(None, arch_repo_id, **arch_kwargs)
            except Exception as arch_err:
                logger.warning(f"Architecture snapshot refresh skipped/failed for {arch_repo_name}: {arch_err}")

        except (GitHubNotFoundError, GitHubRateLimitError, GitHubAPIError) as e:
            if db is not None:
                db.rollback()
                job = db.query(IngestionJob).filter(IngestionJob.id == job_id).first()
                if job:
                    job.status = "failed"
                    job.error_message = e.message
                    job.completed_at = datetime.now(timezone.utc)
                if code_index_enqueued and not code_index_dispatched and repo_id_for_cleanup is not None:
                    idx_rec = (
                        db.query(CodeIndexStatus)
                        .filter(
                            CodeIndexStatus.repository_id == repo_id_for_cleanup,
                            CodeIndexStatus.status == "pending",
                        )
                        .first()
                    )
                    if idx_rec:
                        idx_rec.status = "failed"
                        idx_rec.error_message = f"Repository ingestion failed before code indexing started: {e.message}"
                db.commit()
            logger.error(f"GitHub error in ingestion job {job_id}: {e.message}")
        except Exception as e:
            if db is not None:
                db.rollback()
                job = db.query(IngestionJob).filter(IngestionJob.id == job_id).first()
                if job:
                    job.status = "failed"
                    job.error_message = f"Ingestion error: {str(e)}"
                    job.completed_at = datetime.now(timezone.utc)
                if code_index_enqueued and not code_index_dispatched and repo_id_for_cleanup is not None:
                    idx_rec = (
                        db.query(CodeIndexStatus)
                        .filter(
                            CodeIndexStatus.repository_id == repo_id_for_cleanup,
                            CodeIndexStatus.status == "pending",
                        )
                        .first()
                    )
                    if idx_rec:
                        idx_rec.status = "failed"
                        idx_rec.error_message = f"Repository ingestion failed before code indexing started: {str(e)}"
                db.commit()
            logger.exception(f"Unexpected error in ingestion job {job_id}: {e}")
        finally:
            if db is not None:
                db.close()

    async def _fetch_pull_request_diffs_payload(
        self,
        owner: str,
        repo: str,
        pr_number: int,
        *,
        raise_on_error: bool = False,
    ) -> tuple[list[dict[str, Any]] | BaseException, list[dict[str, Any]] | BaseException]:
        """Fetch PR commits and changed files concurrently without touching the DB session."""
        commits_task = asyncio.ensure_future(
            self.github_client.get_pull_request_commits(owner, repo, pr_number)
        )
        files_task = asyncio.ensure_future(
            self.github_client.get_pull_request_files(owner, repo, pr_number)
        )
        if raise_on_error:
            try:
                raw_commits, raw_files = await asyncio.gather(commits_task, files_task)
                return raw_commits, raw_files
            except BaseException:
                for pending_task in (commits_task, files_task):
                    if not pending_task.done():
                        pending_task.cancel()
                await asyncio.gather(commits_task, files_task, return_exceptions=True)
                raise

        commits_res, files_res = await asyncio.gather(
            commits_task, files_task, return_exceptions=True
        )
        return commits_res, files_res

    def _persist_pull_request_diffs(
        self,
        db: Session,
        repository: Repository,
        pr: PullRequest,
        commits_res: list[dict[str, Any]] | BaseException,
        files_res: list[dict[str, Any]] | BaseException,
        *,
        raise_on_error: bool = False,
    ) -> tuple[int, int]:
        """
        Reconcile PR commits and changed file diffs sequentially on a single SQLAlchemy Session.
        - Removes stale/duplicate Commit and CodeDiff rows removed after force-push/rebase.
        - When `raise_on_error=True`, fails atomically before modifying any Commit/CodeDiff rows.
        - Tracks completeness via `pr.diff_sync_status` ('complete', 'partial', or 'failed').
        """
        from app.services.llm_service import sanitize_error_message

        pr_number = pr.pr_number
        now_utc = datetime.now(timezone.utc)

        for res_item in (commits_res, files_res):
            if isinstance(res_item, asyncio.CancelledError):
                raise res_item

        if raise_on_error:
            if isinstance(commits_res, BaseException):
                db.rollback()
                raise commits_res
            if isinstance(files_res, BaseException):
                db.rollback()
                raise files_res

        commits_err: BaseException | None = commits_res if isinstance(commits_res, BaseException) else None
        files_err: BaseException | None = files_res if isinstance(files_res, BaseException) else None
        commits_ingested = 0
        diffs_ingested = 0

        # 1. Reconcile commits (upsert current SHAs + prune stale/duplicate commits from force-push/rebase)
        if commits_err is not None:
            logger.warning(f"Could not ingest commits for PR #{pr_number}: {commits_err}")
        else:
            try:
                with db.begin_nested():
                    existing_commit_groups: dict[str, list[Commit]] = {}
                    for existing_c in (
                        db.query(Commit)
                        .filter(
                            Commit.repository_id == repository.id,
                            Commit.pull_request_id == pr.id,
                        )
                        .order_by(Commit.id.asc())
                        .all()
                    ):
                        existing_commit_groups.setdefault(existing_c.sha, []).append(existing_c)

                    seen_commit_shas: set[str] = set()
                    for item in commits_res:
                        sha = item.get("sha")
                        if not sha or sha in seen_commit_shas:
                            continue
                        seen_commit_shas.add(sha)

                        commit_info = item.get("commit", {})
                        author_info = commit_info.get("author", {})
                        committed_at = parse_iso_datetime(author_info.get("date")) or now_utc
                        message = commit_info.get("message", "")
                        author_name = author_info.get("name") or (item.get("author", {}) or {}).get("login")
                        author_email = author_info.get("email")
                        html_url = item.get("html_url")

                        matches = existing_commit_groups.get(sha, [])
                        if matches:
                            primary_commit = matches[0]
                            primary_commit.message = message
                            primary_commit.author_name = author_name
                            primary_commit.author_email = author_email
                            primary_commit.committed_at = committed_at
                            primary_commit.html_url = html_url
                            for dup_commit in matches[1:]:
                                db.delete(dup_commit)
                        else:
                            new_commit = Commit(
                                repository_id=repository.id,
                                pull_request_id=pr.id,
                                sha=sha,
                                message=message,
                                author_name=author_name,
                                author_email=author_email,
                                committed_at=committed_at,
                                html_url=html_url,
                            )
                            db.add(new_commit)
                        commits_ingested += 1

                    # Prune stale commits removed after PR rebase or force-push
                    for old_sha, old_group in list(existing_commit_groups.items()):
                        if old_sha not in seen_commit_shas:
                            for stale_commit in old_group:
                                db.delete(stale_commit)
            except Exception as e:
                commits_err = e
                commits_ingested = 0
                logger.warning(f"Could not ingest commits for PR #{pr_number}: {e}")
                if raise_on_error:
                    db.rollback()
                    raise

        # 2. Reconcile changed files & diff patches (upsert + prune removed/duplicate files)
        if files_err is not None:
            logger.warning(f"Could not ingest changed files for PR #{pr_number}: {files_err}")
        else:
            try:
                with db.begin_nested():
                    existing_diff_groups: dict[str, list[CodeDiff]] = {}
                    for existing_d in (
                        db.query(CodeDiff)
                        .filter(
                            CodeDiff.repository_id == repository.id,
                            CodeDiff.pull_request_id == pr.id,
                        )
                        .order_by(CodeDiff.id.asc())
                        .all()
                    ):
                        existing_diff_groups.setdefault(existing_d.filename, []).append(existing_d)

                    seen_filenames: set[str] = set()
                    for f_item in files_res:
                        filename = f_item.get("filename")
                        if not filename or filename in seen_filenames:
                            continue
                        seen_filenames.add(filename)

                        status = f_item.get("status", "modified")
                        additions = f_item.get("additions", 0)
                        deletions = f_item.get("deletions", 0)
                        changes_count = f_item.get("changes", additions + deletions)
                        diff_content = f_item.get("patch")
                        raw_url = f_item.get("raw_url")
                        prev_filename = f_item.get("previous_filename")
                        commit_sha = f_item.get("sha")

                        matches = existing_diff_groups.get(filename, [])
                        if matches:
                            primary_diff = matches[0]
                            primary_diff.status = status
                            primary_diff.additions = additions
                            primary_diff.deletions = deletions
                            primary_diff.changes_count = changes_count
                            primary_diff.diff_content = diff_content
                            primary_diff.raw_url = raw_url
                            primary_diff.previous_filename = prev_filename
                            primary_diff.commit_sha = commit_sha
                            for dup_diff in matches[1:]:
                                db.delete(dup_diff)
                        else:
                            new_diff = CodeDiff(
                                repository_id=repository.id,
                                pull_request_id=pr.id,
                                commit_sha=commit_sha,
                                filename=filename,
                                previous_filename=prev_filename,
                                status=status,
                                additions=additions,
                                deletions=deletions,
                                changes_count=changes_count,
                                diff_content=diff_content,
                                raw_url=raw_url,
                            )
                            db.add(new_diff)
                        diffs_ingested += 1

                    # Prune stale CodeDiff rows removed after PR updates/force-pushes
                    for old_filename, old_group in list(existing_diff_groups.items()):
                        if old_filename not in seen_filenames:
                            for stale_diff in old_group:
                                db.delete(stale_diff)
            except Exception as e:
                files_err = e
                diffs_ingested = 0
                logger.warning(f"Could not ingest changed files for PR #{pr_number}: {e}")
                if raise_on_error:
                    db.rollback()
                    raise

        # 3. Record PR sync completeness state
        err_msgs = [
            sanitize_error_message(str(err))
            for err in (commits_err, files_err)
            if err is not None
        ]
        if not err_msgs:
            pr.diff_sync_status = "complete"
            pr.diffs_synced_at = now_utc
            pr.diff_sync_error = None
        elif commits_err is not None and files_err is not None:
            pr.diff_sync_status = "failed"
            pr.diff_sync_error = "; ".join(err_msgs)[:500]
        else:
            pr.diff_sync_status = "partial"
            pr.diff_sync_error = "; ".join(err_msgs)[:500]

        db.commit()
        return commits_ingested, diffs_ingested

    async def _pre_enrich_pull_requests(
        self,
        db: Session,
        repository: Repository,
        pull_requests: list[PullRequest],
    ) -> None:
        """
        Fetch commits and file diffs for selected PRs concurrently with bounded concurrency,
        then persist all DB writes serially on the single SQLAlchemy Session.
        """
        if not pull_requests:
            return
        semaphore = asyncio.Semaphore(PR_ENRICHMENT_CONCURRENCY)

        async def _fetch_one(pr_obj: PullRequest):
            async with semaphore:
                return await self._fetch_pull_request_diffs_payload(
                    repository.owner,
                    repository.name,
                    pr_obj.pr_number,
                    raise_on_error=False,
                )

        fetched_payloads = await asyncio.gather(
            *(_fetch_one(pr_obj) for pr_obj in pull_requests),
            return_exceptions=True,
        )
        for pr_obj, payload in zip(pull_requests, fetched_payloads):
            if isinstance(payload, BaseException):
                if isinstance(payload, asyncio.CancelledError):
                    raise payload
                logger.warning(f"Could not pre-enrich PR #{pr_obj.pr_number} with diffs: {payload}")
                continue
            commits_res, files_res = payload
            try:
                self._persist_pull_request_diffs(
                    db, repository, pr_obj, commits_res, files_res, raise_on_error=False
                )
            except Exception as diff_err:
                db.rollback()
                logger.warning(f"Could not pre-enrich PR #{pr_obj.pr_number} with diffs: {diff_err}")

    async def ingest_pull_request_diffs(
        self,
        db: Session,
        repository: Repository,
        pr: PullRequest,
        raise_on_error: bool = False,
    ) -> tuple[int, int]:
        """
        Fetches and ingests the commits and file diff patches for a given pull request.
        Returns (commits_count, diffs_count).
        """
        async with _github_client_session(self.github_client):
            try:
                commits_res, files_res = await self._fetch_pull_request_diffs_payload(
                    repository.owner,
                    repository.name,
                    pr.pr_number,
                    raise_on_error=raise_on_error,
                )
            except Exception as e:
                logger.warning(f"Could not ingest commits/files for PR #{pr.pr_number}: {e}")
                if raise_on_error:
                    db.rollback()
                    raise
                return 0, 0
        return self._persist_pull_request_diffs(
            db, repository, pr, commits_res, files_res, raise_on_error=raise_on_error
        )


_ORIGINAL_INGEST_PR_DIFFS = IngestionService.ingest_pull_request_diffs
