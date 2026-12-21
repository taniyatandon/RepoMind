import asyncio
from datetime import datetime, timedelta, timezone
import hashlib
import logging
import os
from pathlib import Path
import re
from typing import Any
import uuid
from urllib.parse import quote
import httpx
from sqlalchemy import update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker
from app.config import settings
from app.database import SessionLocal
from app.models.code_chunk import CodeChunk
from app.models.code_index_status import CodeIndexStatus
from app.models.repository import Repository
from app.services.code_chunker import EXTENSION_TO_LANGUAGE, FILENAME_TO_LANGUAGE, CodeChunker
from app.services.embedding_service import EmbeddingService, HASH_PROVIDERS
from app.services.github_client import GitHubAuthError, GitHubClient, GitHubRateLimitError
from app.services.vector_store.outbox_service import (
    enqueue_file_deletes,
    enqueue_file_upsert,
    schedule_outbox_drain,
)

logger = logging.getLogger(__name__)
_BACKGROUND_INDEX_TASKS: dict[int, asyncio.Task[Any]] = {}
STALE_CODE_INDEXING_SECONDS = 900
CODE_FILE_BATCH_SIZE = 25
CODE_ASYNC_EMBED_CONCURRENCY = 8
SQLITE_IN_CLAUSE_LIMIT = 500


class CodeIndexingConflictError(Exception):
    """Raised when code indexing is already running for the target repository."""


def build_github_blob_url(html_url: str | None, branch: str | None, file_path: str) -> str | None:
    """Builds a URL-encoded GitHub blob link preserving path slashes while escaping special characters."""
    if not html_url:
        return None
    clean_base = html_url.rstrip("/")
    safe_branch = quote((branch or "HEAD").strip("/"), safe="/")
    safe_path = quote(file_path.lstrip("/"), safe="/")
    return f"{clean_base}/blob/{safe_branch}/{safe_path}"

# Excluded directory and file patterns
EXCLUDED_PATTERNS = [
    r"(^|/)\.git(/|$)",
    r"(^|/)node_modules(/|$)",
    r"(^|/)\.?venv(/|$)",
    r"(^|/)__pycache__(/|$)",
    r"(^|/)\.pytest_cache(/|$)",
    r"(^|/)dist(/|$)",
    r"(^|/)build(/|$)",
    r"(^|/)\.next(/|$)",
    r"(^|/)\.nuxt(/|$)",
    r"(^|/)target(/|$)",
    r"(^|/)vendor(/|$)",
    r"\.min\.(js|css)$",
    r"\.map$",
    r"\.lock$",
    r"package-lock\.json$",
    r"yarn\.lock$",
    r"pnpm-lock\.yaml$",
    r"\.(png|jpg|jpeg|gif|svg|ico|webp|mp4|webm|mp3|wav|pdf|zip|tar|gz|7z|exe|dll|so|dylib|bin|pyc|class)$",
]

_COMPILED_EXCLUDED_PATTERNS = [re.compile(pattern, re.IGNORECASE) for pattern in EXCLUDED_PATTERNS]

CORE_CODE_EXTENSIONS = {
    ".py", ".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs",
    ".go", ".rs", ".java", ".cpp", ".cc", ".cxx", ".c", ".h", ".hpp",
    ".cs", ".rb", ".php", ".swift", ".kt", ".kts", ".sql", ".scala",
    ".dart", ".lua", ".nix", ".vue", ".svelte", ".r", ".ex", ".exs",
    ".hs", ".proto", ".sol", ".sh", ".bash", ".zsh", ".ps1",
}

class CodeIndexingService:
    def __init__(
        self,
        github_client: GitHubClient | None = None,
        embedding_service: EmbeddingService | None = None,
        chunker: CodeChunker | None = None,
    ):
        self.github_client = github_client or GitHubClient()
        self.embedding_service = embedding_service or EmbeddingService()
        self.chunker = chunker or CodeChunker(
            chunk_size_lines=settings.CODE_CHUNK_SIZE_LINES,
            overlap_lines=settings.CODE_CHUNK_OVERLAP_LINES,
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )

    def is_excluded_path(self, file_path: str) -> bool:
        normalized = file_path.replace("\\", "/")
        return any(pattern.search(normalized) for pattern in _COMPILED_EXCLUDED_PATTERNS)

    def is_supported_language(self, file_path: str) -> bool:
        path_obj = Path(file_path)
        ext = path_obj.suffix.lower()
        return ext in EXTENSION_TO_LANGUAGE or path_obj.name.lower() in FILENAME_TO_LANGUAGE

    def file_priority(self, path: str, repo_name: str = "") -> int:
        """
        Prioritizes core application source code over documentation and test fixtures
        to guarantee framework logic is indexed within the repository file limit.
        """
        normalized = path.replace("\\", "/").lower()
        ext = Path(normalized).suffix

        is_doc = any(part in normalized for part in (
            "/docs/", "docs/", "/docs_src/", "docs_src/",
            "/documentation/", "/locale/", "/translations/",
            "/examples/", "examples/", "/tutorial/", "tutorial/",
            "/tutorials/", "tutorials/", "/benchmarks/", "benchmarks/",
        )) or ext in (".md", ".html", ".css")
        is_test = any(part in normalized for part in ("/tests/", "tests/", "/test/", "test/", "/spec/", "/specs/", "/fixtures/"))
        is_config = ext in (".yml", ".yaml", ".json", ".toml", ".sh", ".bash")
        is_script = any(part in normalized for part in ("/scripts/", "scripts/", "/tools/", "tools/"))

        is_core_dir = False
        if repo_name:
            clean_repo = repo_name.lower().replace("-", "_")
            is_core_dir = normalized.startswith(f"{clean_repo}/") or normalized.startswith(f"{repo_name.lower()}/")
        is_core_dir = is_core_dir or any(normalized.startswith(prefix) for prefix in ("src/", "app/", "lib/"))

        if ext in CORE_CODE_EXTENSIONS and not is_doc and not is_test:
            if is_core_dir:
                return 0  # Highest priority: core framework/application code
            if not is_script:
                return 1  # Root/top-level source code
            return 2      # Utility scripts and tools
        if ext in CORE_CODE_EXTENSIONS and is_test:
            return 3      # Tests
        if is_config and not is_doc:
            return 4      # Build and workflow configs
        if is_doc:
            return 5      # Documentation and tutorial examples
        return 6

    @staticmethod
    def compute_content_hash(content: str) -> str:
        """Computes a reliable SHA-256 hash for raw file text."""
        normalized = content.replace("\r\n", "\n").replace("\r", "\n").strip()
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def get_or_create_status(self, db: Session, repo_id: int) -> CodeIndexStatus:
        status_rec = (
            db.query(CodeIndexStatus)
            .filter(CodeIndexStatus.repository_id == repo_id)
            .first()
        )
        if not status_rec:
            status_rec = CodeIndexStatus(
                repository_id=repo_id,
                status="not_indexed",
                total_files=0,
                indexed_chunks=0,
            )
            db.add(status_rec)
            try:
                db.commit()
                db.refresh(status_rec)
            except IntegrityError:
                db.rollback()
                status_rec = (
                    db.query(CodeIndexStatus)
                    .filter(CodeIndexStatus.repository_id == repo_id)
                    .first()
                )
        return status_rec

    def _reclaim_stale_status(self, db: Session, repository_id: int) -> None:
        """Reclaims stale DB indexing locks whose heartbeat exceeded STALE_CODE_INDEXING_SECONDS."""
        existing_task = _BACKGROUND_INDEX_TASKS.get(repository_id)
        if existing_task is not None and not existing_task.done():
            return
        status_rec = (
            db.query(CodeIndexStatus)
            .filter(
                CodeIndexStatus.repository_id == repository_id,
                CodeIndexStatus.status.in_(["pending", "indexing"]),
            )
            .first()
        )
        if not status_rec:
            return
        last_seen = status_rec.heartbeat_at or status_rec.started_at
        if last_seen is None:
            return
        if last_seen.tzinfo is None:
            last_seen = last_seen.replace(tzinfo=timezone.utc)
        now_utc = datetime.now(timezone.utc)
        if (now_utc - last_seen) >= timedelta(seconds=STALE_CODE_INDEXING_SECONDS):
            status_rec.status = "failed"
            status_rec.error_message = "Recovered stale in-progress code indexing job after timeout."
            db.commit()

    def enqueue_repository_indexing(
        self,
        db: Session,
        repository_id: int,
        *,
        allow_reindex: bool = False,
    ) -> tuple[CodeIndexStatus, bool]:
        """
        Atomically transitions a repository's CodeIndexStatus to 'pending' in the database
        so duplicate or concurrent background indexing jobs are prevented across workers.
        """
        status_rec = self.get_or_create_status(db, repository_id)
        self._reclaim_stale_status(db, repository_id)

        blocked_statuses = ["pending", "indexing"]
        if not allow_reindex:
            blocked_statuses.append("indexed")

        now_utc = datetime.now(timezone.utc)
        res = db.execute(
            update(CodeIndexStatus)
            .where(
                CodeIndexStatus.repository_id == repository_id,
                CodeIndexStatus.status.notin_(blocked_statuses),
            )
            .values(
                status="pending",
                started_at=now_utc,
                heartbeat_at=now_utc,
                error_message=None,
            )
        )
        if (res.rowcount or 0) != 1:
            db.rollback()
            db.refresh(status_rec)
            return status_rec, False

        db.commit()
        db.refresh(status_rec)
        return status_rec, True

    async def index_repository_code(
        self,
        db: Session,
        repository: Repository,
        max_files: int | None = None,
        *,
        from_queued_pending: bool = False,
    ) -> CodeIndexStatus:
        """
        Content-aware incremental indexing engine:
        - Reuses chunks and embeddings for unchanged files.
        - Reprocesses and atomically replaces modified files.
        - Safely prunes deleted files and their obsolete chunks.
        - Recovers gracefully from failure without corrupting valid data.
        """
        max_files = max_files or settings.MAX_INDEXED_FILES_PER_REPO
        status_rec = self.get_or_create_status(db, repository.id)
        if not from_queued_pending:
            self._reclaim_stale_status(db, repository.id)

        now_utc = datetime.now(timezone.utc)
        if from_queued_pending:
            claim_stmt = (
                update(CodeIndexStatus)
                .where(
                    CodeIndexStatus.repository_id == repository.id,
                    CodeIndexStatus.status == "pending",
                )
                .values(
                    status="indexing",
                    started_at=now_utc,
                    heartbeat_at=now_utc,
                    error_message=None,
                )
            )
        else:
            if status_rec.status in ("pending", "indexing"):
                raise CodeIndexingConflictError(
                    f"Code indexing is already in progress for '{repository.full_name}'."
                )
            claim_stmt = (
                update(CodeIndexStatus)
                .where(
                    CodeIndexStatus.repository_id == repository.id,
                    CodeIndexStatus.status.notin_(["pending", "indexing"]),
                )
                .values(
                    status="indexing",
                    started_at=now_utc,
                    heartbeat_at=now_utc,
                    error_message=None,
                )
            )

        claim_res = db.execute(claim_stmt)
        if (claim_res.rowcount or 0) != 1:
            db.rollback()
            raise CodeIndexingConflictError(
                f"Code indexing is already in progress for '{repository.full_name}'."
            )

        repo_id_val = repository.id
        repo_full_name = repository.full_name
        repo_html_url = repository.html_url
        db.commit()
        db.refresh(status_rec)

        stats = {
            "files_total": 0,
            "files_indexed_new": 0,
            "files_modified": 0,
            "files_unchanged": 0,
            "files_deleted": 0,
            "chunks_reused": 0,
            "chunks_created": 0,
            "embeddings_reused": 0,
            "embeddings_created": 0,
        }

        try:
            owner = repository.owner
            repo_name = repository.name
            if not getattr(repository, "vector_generation", None):
                repository.vector_generation = str(uuid.uuid4())
                db.flush()
            repo_generation = repository.vector_generation
            active_provider = self.embedding_service.provider
            active_model = self.embedding_service.model
            active_dim = self.embedding_service.dimension

            # 1. Fetch complete repository tree from GitHub (with truncation & branch metadata)
            tree_entries: list[dict[str, Any]] = []
            tree_truncated = False
            tree_fetch_failed = False
            tree_error_message: str | None = None
            resolved_branch = "main"
            try:
                tree_meta = await self.github_client.get_repository_tree_with_metadata(owner, repo_name)
                if isinstance(tree_meta, dict) and isinstance(tree_meta.get("tree"), list):
                    tree_entries = tree_meta["tree"]
                    tree_truncated = bool(tree_meta.get("truncated", False))
                    if isinstance(tree_meta.get("branch"), str) and tree_meta.get("branch"):
                        resolved_branch = tree_meta["branch"]
                    if tree_truncated:
                        logger.warning(
                            f"GitHub repository tree for {repository.full_name} is truncated; "
                            "existing chunks outside the truncated tree will be preserved."
                        )
                else:
                    # Compatibility fallback for test mocks overriding only get_repository_tree()
                    fallback_tree = await self.github_client.get_repository_tree(owner, repo_name)
                    if isinstance(fallback_tree, list):
                        tree_entries = fallback_tree
                    else:
                        tree_fetch_failed = True
                        tree_error_message = "GitHub returned an invalid repository tree response."
            except Exception as e:
                logger.warning(f"Failed to fetch GitHub tree for {repository.full_name}: {e}")
                tree_fetch_failed = True
                tree_error_message = str(e)

            if tree_fetch_failed:
                # Preserve existing indexed chunks & report failed status rather than deleting valid data
                existing_chunks_cnt = (
                    db.query(CodeChunk)
                    .filter(CodeChunk.repository_id == repository.id, CodeChunk.source_type == "code")
                    .count()
                )
                existing_files_cnt = (
                    db.query(CodeChunk.file_path)
                    .filter(CodeChunk.repository_id == repository.id, CodeChunk.source_type == "code")
                    .distinct()
                    .count()
                )
                status_rec.total_files = existing_files_cnt
                status_rec.indexed_chunks = existing_chunks_cnt
                status_rec.status = "failed"
                status_rec.error_message = tree_error_message or "Failed to fetch repository tree from GitHub."
                db.commit()
                db.refresh(status_rec)
                return status_rec

            # Filter and prioritize valid source code files (deduplicated by path)
            valid_files: list[dict[str, Any]] = []
            seen_tree_paths: set[str] = set()
            for entry in tree_entries:
                path = entry.get("path", "")
                mode = entry.get("type", "")
                size = entry.get("size", 0)

                if mode != "blob" or not path or path in seen_tree_paths:
                    continue
                if self.is_excluded_path(path):
                    continue
                if not self.is_supported_language(path):
                    continue
                if size > settings.MAX_FILE_SIZE_BYTES:
                    continue

                seen_tree_paths.add(path)
                valid_files.append(entry)

            # Sort by priority (core source code first, then configs, then docs)
            valid_files.sort(key=lambda f: (self.file_priority(f["path"], repo_name), f["path"]))
            valid_files = valid_files[:max_files]
            stats["files_total"] = len(valid_files)

            # 2. Query existing indexed file records for this repository
            existing_chunks = (
                db.query(
                    CodeChunk.file_path,
                    CodeChunk.commit_sha,
                    CodeChunk.file_hash,
                    CodeChunk.embedding_dim,
                    CodeChunk.embedding_provider,
                    CodeChunk.embedding_model,
                    CodeChunk.embedding_version,
                    CodeChunk.embedding.isnot(None).label("has_embedding"),
                )
                .filter(
                    CodeChunk.repository_id == repository.id,
                    CodeChunk.source_type == "code",
                )
                .all()
            )

            existing_files_map: dict[str, dict[str, Any]] = {}
            for chunk in existing_chunks:
                fp = chunk.file_path
                chunk_ok = bool(chunk.has_embedding) and self.embedding_service.is_compatible_metadata(
                    stored_provider=chunk.embedding_provider,
                    stored_model=chunk.embedding_model,
                    stored_dim=chunk.embedding_dim,
                    stored_version=chunk.embedding_version,
                )
                if fp not in existing_files_map:
                    existing_files_map[fp] = {
                        "commit_sha": chunk.commit_sha,
                        "file_hash": chunk.file_hash,
                        "embedding_dim": chunk.embedding_dim,
                        "embedding_provider": chunk.embedding_provider,
                        "embedding_model": chunk.embedding_model,
                        "embedding_version": chunk.embedding_version,
                        "all_compatible": chunk_ok,
                        "chunk_count": 0,
                    }
                else:
                    existing_files_map[fp]["all_compatible"] = (
                        existing_files_map[fp]["all_compatible"] and chunk_ok
                    )
                existing_files_map[fp]["chunk_count"] += 1

            # 3. Detect and prune deleted files (only when tree is complete and untruncated)
            current_paths = set(entry["path"] for entry in valid_files)
            deleted_paths = (set(existing_files_map.keys()) - current_paths) if not tree_truncated else set()
            if deleted_paths:
                logger.info(f"Purging {len(deleted_paths)} obsolete files from code index for {repository.full_name}")
                db.query(CodeChunk).filter(
                    CodeChunk.repository_id == repository.id,
                    CodeChunk.source_type == "code",
                    CodeChunk.file_path.in_(deleted_paths),
                ).delete(synchronize_session=False)
                enqueue_file_deletes(
                    db,
                    repository_id=repository.id,
                    repo_generation=repo_generation,
                    file_paths=sorted(deleted_paths),
                )
                db.commit()
                stats["files_deleted"] = len(deleted_paths)

            successfully_indexed_files = 0

            # 4a. Separate unchanged files from candidate downloads & fetch in bounded concurrency
            files_to_fetch: list[dict[str, Any]] = []
            files_unchanged: list[dict[str, Any]] = []
            for file_entry in valid_files:
                path = file_entry["path"]
                blob_sha = file_entry.get("sha")
                prev_record = existing_files_map.get(path)
                if (
                    prev_record is not None
                    and blob_sha
                    and prev_record.get("commit_sha") == blob_sha
                    and prev_record.get("all_compatible") is True
                ):
                    files_unchanged.append(file_entry)
                else:
                    files_to_fetch.append(file_entry)

            for file_entry in files_unchanged:
                prev_record = existing_files_map[file_entry["path"]]
                stats["files_unchanged"] += 1
                stats["chunks_reused"] += prev_record["chunk_count"]
                stats["embeddings_reused"] += prev_record["chunk_count"]
                successfully_indexed_files += 1

            fetched_contents: dict[str, Any] = {}
            if files_to_fetch:
                sem = asyncio.Semaphore(8)
                use_shared_client = (
                    getattr(getattr(self.github_client, "get_file_content", None), "__func__", None)
                    is GitHubClient.get_file_content
                )

                async def _download_one(
                    entry_path: str, shared_client: httpx.AsyncClient | None
                ) -> tuple[str, Any]:
                    async with sem:
                        try:
                            if use_shared_client and shared_client is not None:
                                text_val = await self.github_client.get_file_content(
                                    owner, repo_name, entry_path, ref=resolved_branch, client=shared_client
                                )
                            else:
                                text_val = await self.github_client.get_file_content(
                                    owner, repo_name, entry_path
                                )
                            return entry_path, text_val
                        except Exception as dl_err:
                            return entry_path, dl_err

                if use_shared_client:
                    async with httpx.AsyncClient(timeout=15.0, trust_env=False) as shared_client:
                        dl_results = await asyncio.gather(
                            *(_download_one(fe["path"], shared_client) for fe in files_to_fetch)
                        )
                else:
                    dl_results = await asyncio.gather(
                        *(_download_one(fe["path"], None) for fe in files_to_fetch)
                    )
                fetched_contents = dict(dl_results)

            # 4b. Inspect downloaded contents, separate content-unchanged vs modified/new, and chunk in worker thread
            first_download_error: str | None = None
            rate_limited_or_auth_error: str | None = None
            valid_downloaded: list[tuple[dict[str, Any], str]] = []
            for file_entry in files_to_fetch:
                path = file_entry["path"]
                content = fetched_contents.get(path)
                if isinstance(content, Exception):
                    if isinstance(content, (GitHubRateLimitError, GitHubAuthError)) and not rate_limited_or_auth_error:
                        rate_limited_or_auth_error = str(content)
                    if not first_download_error:
                        first_download_error = str(content)
                    logger.warning(f"Failed to download file {path} during indexing: {content}")
                    continue
                if not isinstance(content, str) or len(content.strip()) < 10:
                    continue
                valid_downloaded.append((file_entry, content))

            def _chunk_downloaded_files_cpu(
                downloaded_items: list[tuple[dict[str, Any], str]],
            ) -> tuple[
                list[tuple[dict[str, Any], str]],
                list[tuple[dict[str, Any], str, list[Any]]],
            ]:
                unchanged_after_hash: list[tuple[dict[str, Any], str]] = []
                to_index: list[tuple[dict[str, Any], str, list[Any]]] = []
                for entry, text_val in downloaded_items:
                    fpath = entry["path"]
                    prev_rec = existing_files_map.get(fpath)
                    c_hash = self.compute_content_hash(text_val)
                    if (
                        prev_rec is not None
                        and prev_rec.get("file_hash") == c_hash
                        and prev_rec.get("all_compatible") is True
                    ):
                        unchanged_after_hash.append((entry, c_hash))
                        continue
                    file_chunks = self.chunker.chunk_file_content(fpath, text_val)
                    if file_chunks:
                        to_index.append((entry, c_hash, file_chunks))
                return unchanged_after_hash, to_index

            sha_unchanged_items, files_to_index = (
                await asyncio.to_thread(_chunk_downloaded_files_cpu, valid_downloaded)
                if valid_downloaded
                else ([], [])
            )

            # Batch commit_sha updates for files whose content hash matched existing compatible chunks
            sha_updates: list[tuple[str, str]] = []
            for entry, _ in sha_unchanged_items:
                fpath = entry["path"]
                blob_sha = entry.get("sha")
                prev_rec = existing_files_map[fpath]
                stats["files_unchanged"] += 1
                stats["chunks_reused"] += prev_rec["chunk_count"]
                stats["embeddings_reused"] += prev_rec["chunk_count"]
                successfully_indexed_files += 1
                if blob_sha and prev_rec.get("commit_sha") != blob_sha:
                    sha_updates.append((fpath, blob_sha))

            if sha_updates:
                for fpath, blob_sha in sha_updates:
                    db.query(CodeChunk).filter(
                        CodeChunk.repository_id == repository.id,
                        CodeChunk.source_type == "code",
                        CodeChunk.file_path == fpath,
                    ).update({"commit_sha": blob_sha}, synchronize_session=False)
                db.commit()

            # 4c. Bulk chunk-hash lookup across all candidate chunks (replaces per-chunk N+1 SELECTs)
            reusable_embeddings_by_hash: dict[str, list[float]] = {}
            unique_hashes = list(
                {c.chunk_hash for _, _, f_chunks in files_to_index for c in f_chunks}
            )
            for offset in range(0, len(unique_hashes), SQLITE_IN_CLAUSE_LIMIT):
                hash_slice = unique_hashes[offset : offset + SQLITE_IN_CLAUSE_LIMIT]
                cand_query = db.query(
                    CodeChunk.chunk_hash,
                    CodeChunk.embedding,
                    CodeChunk.embedding_provider,
                    CodeChunk.embedding_model,
                    CodeChunk.embedding_dim,
                    CodeChunk.embedding_version,
                ).filter(
                    CodeChunk.repository_id == repository.id,
                    CodeChunk.chunk_hash.in_(hash_slice),
                    CodeChunk.embedding.isnot(None),
                    CodeChunk.embedding_provider == active_provider,
                )
                if active_dim is not None:
                    cand_query = cand_query.filter(CodeChunk.embedding_dim == active_dim)
                for ch_hash, emb_vec, emb_prov, emb_model, emb_dim, emb_ver in cand_query.all():
                    if ch_hash in reusable_embeddings_by_hash:
                        continue
                    if not isinstance(emb_vec, (list, tuple)) or len(emb_vec) == 0:
                        continue
                    if self.embedding_service.is_compatible_metadata(
                        stored_provider=emb_prov,
                        stored_model=emb_model,
                        stored_dim=emb_dim,
                        stored_version=emb_ver,
                        stored_vector=emb_vec,
                    ):
                        reusable_embeddings_by_hash[ch_hash] = list(emb_vec)

            # 4d. Process new/modified files in bounded batches (worker-thread local embeddings + batched DB writes)
            uses_sync_hash_embeddings = (
                getattr(self.embedding_service, "provider", None) in HASH_PROVIDERS
                and getattr(getattr(self.embedding_service, "get_embedding", None), "__func__", None)
                is EmbeddingService.get_embedding
                and getattr(getattr(self.embedding_service, "embed_local_with_metadata", None), "__func__", None)
                is EmbeddingService.embed_local_with_metadata
            )
            base_reused_meta = self.embedding_service.expected_metadata()

            def _embed_batch_local_cpu(
                file_batch: list[tuple[dict[str, Any], str, list[Any]]],
            ) -> list[tuple[dict[str, Any], str, list[tuple[Any, list[float], dict[str, Any], bool]]]]:
                prepared_batch = []
                for entry, c_hash, f_chunks in file_batch:
                    chunk_tuples = []
                    for chunk in f_chunks:
                        cached_vec = reusable_embeddings_by_hash.get(chunk.chunk_hash)
                        if cached_vec is not None:
                            emb_meta = dict(base_reused_meta)
                            emb_meta["dim"] = len(cached_vec)
                            chunk_tuples.append((chunk, cached_vec, emb_meta, True))
                        else:
                            emb_vec, emb_meta = self.embedding_service.embed_local_with_metadata(chunk.content)
                            chunk_tuples.append((chunk, emb_vec, emb_meta, False))
                    prepared_batch.append((entry, c_hash, chunk_tuples))
                return prepared_batch

            for batch_start in range(0, len(files_to_index), CODE_FILE_BATCH_SIZE):
                file_batch = files_to_index[batch_start : batch_start + CODE_FILE_BATCH_SIZE]

                if uses_sync_hash_embeddings:
                    embedded_batch = await asyncio.to_thread(_embed_batch_local_cpu, file_batch)
                else:
                    # Async provider or test-patched get_embedding(): compute with bounded concurrency before DB writes
                    sem_embed = asyncio.Semaphore(CODE_ASYNC_EMBED_CONCURRENCY)

                    async def _resolve_chunk_async(chunk_obj: Any):
                        cached_vec = reusable_embeddings_by_hash.get(chunk_obj.chunk_hash)
                        if cached_vec is not None:
                            emb_meta = dict(base_reused_meta)
                            emb_meta["dim"] = len(cached_vec)
                            return chunk_obj, cached_vec, emb_meta, True
                        async with sem_embed:
                            emb_vec = await self.embedding_service.get_embedding(chunk_obj.content)
                            emb_meta = self.embedding_service.resolve_embedding_metadata(emb_vec)
                            return chunk_obj, emb_vec, emb_meta, False

                    embedded_batch = []
                    for entry, c_hash, f_chunks in file_batch:
                        resolved_chunks = list(
                            await asyncio.gather(*(_resolve_chunk_async(ch) for ch in f_chunks))
                        )
                        embedded_batch.append((entry, c_hash, resolved_chunks))

                # Build ORM records and persist entire batch in one transaction (zero await inside)
                batch_now = datetime.now(timezone.utc)
                modified_paths: list[str] = []
                batch_new_chunks: list[CodeChunk] = []
                batch_upserted_paths: list[str] = []
                batch_modified_count = 0
                batch_new_count = 0
                batch_reused_embs = 0
                batch_created_embs = 0

                for entry, c_hash, resolved_chunks in embedded_batch:
                    fpath = entry["path"]
                    blob_sha = entry.get("sha")
                    prev_rec = existing_files_map.get(fpath)
                    if prev_rec is not None:
                        modified_paths.append(fpath)
                        batch_modified_count += 1
                    else:
                        batch_new_count += 1
                    batch_upserted_paths.append(fpath)
                    source_url = build_github_blob_url(repo_html_url, resolved_branch, fpath)

                    for chunk, emb, emb_meta, was_reused in resolved_chunks:
                        if was_reused:
                            batch_reused_embs += 1
                        else:
                            batch_created_embs += 1
                        batch_new_chunks.append(
                            CodeChunk(
                                repository_id=repo_id_val,
                                file_path=chunk.file_path,
                                language=chunk.language,
                                start_line=chunk.start_line,
                                end_line=chunk.end_line,
                                chunk_hash=chunk.chunk_hash,
                                content=chunk.content,
                                commit_sha=blob_sha,
                                embedding=emb,
                                source_type="code",
                                document_id=fpath,
                                source_url=source_url,
                                chunk_metadata={
                                    "file_path": fpath,
                                    "size": len(chunk.content),
                                    "file_hash": c_hash,
                                    "dimension": len(emb),
                                    "embedding_representation": emb_meta["representation"],
                                    "embedding_version": emb_meta["version"],
                                },
                                file_hash=c_hash,
                                embedding_provider=emb_meta["provider"],
                                embedding_model=emb_meta["model"],
                                embedding_dim=len(emb),
                                embedding_version=emb_meta["version"],
                                indexed_at=batch_now,
                            )
                        )

                try:
                    with db.begin_nested():
                        if modified_paths:
                            for del_offset in range(0, len(modified_paths), SQLITE_IN_CLAUSE_LIMIT):
                                del_slice = modified_paths[del_offset : del_offset + SQLITE_IN_CLAUSE_LIMIT]
                                (
                                    db.query(CodeChunk)
                                    .filter(
                                        CodeChunk.repository_id == repo_id_val,
                                        CodeChunk.source_type == "code",
                                        CodeChunk.file_path.in_(del_slice),
                                    )
                                    .delete(synchronize_session=False)
                                )
                        if batch_new_chunks:
                            db.add_all(batch_new_chunks)
                        for up_path in batch_upserted_paths:
                            enqueue_file_upsert(
                                db,
                                repository_id=repo_id_val,
                                repo_generation=repo_generation,
                                file_path=up_path,
                            )

                    stats["files_modified"] += batch_modified_count
                    stats["files_indexed_new"] += batch_new_count
                    stats["embeddings_reused"] += batch_reused_embs
                    stats["embeddings_created"] += batch_created_embs
                    stats["chunks_created"] += len(batch_new_chunks)
                    successfully_indexed_files += len(batch_upserted_paths)

                    # Live progress & heartbeat update for UI polling while status='indexing'
                    status_rec.total_files = successfully_indexed_files
                    status_rec.indexed_chunks = stats["chunks_reused"] + stats["chunks_created"]
                    status_rec.heartbeat_at = datetime.now(timezone.utc)
                    db.commit()
                    logger.info(
                        "Code indexing progress for %s: %d/%d files processed (%d chunks)",
                        repo_full_name,
                        successfully_indexed_files,
                        stats["files_total"],
                        status_rec.indexed_chunks,
                    )
                except Exception as batch_err:
                    if not first_download_error:
                        first_download_error = str(batch_err)
                    logger.warning(f"Failed to persist code indexing batch for {repo_full_name}: {batch_err}")
                    db.rollback()

                await asyncio.sleep(0)

            # 5. Query actual state from database for total file and chunk counts
            actual_chunks = (
                db.query(CodeChunk)
                .filter(
                    CodeChunk.repository_id == repo_id_val,
                    CodeChunk.source_type == "code",
                )
                .count()
            )
            actual_files = (
                db.query(CodeChunk.file_path)
                .filter(
                    CodeChunk.repository_id == repo_id_val,
                    CodeChunk.source_type == "code",
                )
                .distinct()
                .count()
            )

            status_rec.total_files = actual_files
            status_rec.indexed_chunks = actual_chunks
            status_rec.last_indexed_at = datetime.now(timezone.utc)

            if len(valid_files) == 0:
                if actual_chunks == 0:
                    status_rec.status = "not_indexed"
                    status_rec.error_message = (
                        "No supported source files found in repository."
                        if len(tree_entries) > 0
                        else "Repository tree contains no source files."
                    )
                else:
                    status_rec.status = "partially_indexed"
                    status_rec.error_message = "No supported files matched in latest tree; existing chunks were preserved."
            elif successfully_indexed_files == 0:
                if actual_chunks == 0:
                    status_rec.status = "failed"
                    status_rec.error_message = (
                        rate_limited_or_auth_error
                        or first_download_error
                        or "Failed to download or index any source files."
                    )
                else:
                    status_rec.status = "partially_indexed"
                    status_rec.error_message = (
                        rate_limited_or_auth_error
                        or "New/modified files failed during indexing; existing chunks were preserved."
                    )
            elif tree_truncated or successfully_indexed_files < len(valid_files):
                status_rec.status = "indexed" if not tree_truncated and actual_chunks > 0 and successfully_indexed_files > 0 else "partially_indexed"
                if tree_truncated:
                    status_rec.error_message = "GitHub repository tree was truncated; only a subset of files was indexed."
                elif rate_limited_or_auth_error:
                    status_rec.error_message = rate_limited_or_auth_error
            else:
                status_rec.status = "indexed"

            db.commit()
            db.refresh(status_rec)

            if stats["files_deleted"] or stats["files_modified"] or stats["files_indexed_new"]:
                schedule_outbox_drain()

            logger.info(
                f"Completed incremental indexing for {repo_full_name}: "
                f"{stats['files_unchanged']} unchanged, {stats['files_indexed_new']} new, "
                f"{stats['files_modified']} modified, {stats['files_deleted']} deleted, "
                f"{stats['chunks_reused']} chunks reused, {stats['chunks_created']} chunks created."
            )
            return status_rec

        except Exception as err:
            logger.error(f"Repository indexing failed for {repo_full_name}: {err}")
            db.rollback()
            status_rec = self.get_or_create_status(db, repo_id_val)
            status_rec.status = "failed"
            status_rec.error_message = str(err)
            db.commit()
            db.refresh(status_rec)
            return status_rec


async def run_background_indexing(
    repository_id: int,
    *,
    bind: Any | None = None,
    github_token: str | None = None,
    github_client: GitHubClient | None = None,
    from_queued_pending: bool = True,
) -> CodeIndexStatus | None:
    """
    Executes repository source code indexing inside its own isolated DB session.
    Guarantees existing indexed chunks are preserved on failure and 'pending'/'indexing'
    states always resolve cleanly to 'indexed', 'partially_indexed', or 'failed'.
    """
    session_factory = (
        sessionmaker(autocommit=False, autoflush=False, bind=bind)
        if bind is not None
        else SessionLocal
    )
    db = session_factory()
    try:
        repo = db.query(Repository).filter(Repository.id == repository_id).first()
        if not repo:
            return None
        active_client = github_client or (GitHubClient(token=github_token) if github_token else None)
        service = CodeIndexingService(github_client=active_client)
        return await service.index_repository_code(
            db,
            repo,
            from_queued_pending=from_queued_pending,
        )
    except CodeIndexingConflictError:
        return None
    except Exception as exc:
        logger.exception("Background code indexing failed for repository %s: %s", repository_id, exc)
        try:
            db.rollback()
            status_rec = (
                db.query(CodeIndexStatus)
                .filter(CodeIndexStatus.repository_id == repository_id)
                .first()
            )
            if status_rec and status_rec.status in ("pending", "indexing"):
                status_rec.status = "failed"
                status_rec.error_message = str(exc) or "Background code indexing failed unexpectedly."
                db.commit()
        except Exception:
            db.rollback()
        return None
    finally:
        db.close()


def schedule_background_indexing(
    repository_id: int,
    *,
    bind: Any | None = None,
    github_token: str | None = None,
    github_client: GitHubClient | None = None,
    from_queued_pending: bool = True,
) -> asyncio.Task[Any] | None:
    """
    Schedules non-blocking background code indexing for a repository on the active event loop,
    deduplicating concurrent tasks per repository_id.
    """
    existing = _BACKGROUND_INDEX_TASKS.get(repository_id)
    if existing is not None and not existing.done():
        return existing

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        logger.warning("No running asyncio loop to schedule background indexing for repository %s.", repository_id)
        return None

    task = asyncio.create_task(
        run_background_indexing(
            repository_id,
            bind=bind,
            github_token=github_token,
            github_client=github_client,
            from_queued_pending=from_queued_pending,
        )
    )
    _BACKGROUND_INDEX_TASKS[repository_id] = task

    def _cleanup(finished: asyncio.Task[Any]) -> None:
        if _BACKGROUND_INDEX_TASKS.get(repository_id) is finished:
            _BACKGROUND_INDEX_TASKS.pop(repository_id, None)
        if not finished.cancelled():
            exc = finished.exception()
            if exc is not None:
                logger.error("Unhandled exception in background indexing task for repo %s: %s", repository_id, exc)

    task.add_done_callback(_cleanup)
    return task


def get_background_indexing_task(repository_id: int) -> asyncio.Task[Any] | None:
    """Returns any active asyncio background indexing task for `repository_id`, if present."""
    task = _BACKGROUND_INDEX_TASKS.get(repository_id)
    if task is not None and not task.done():
        return task
    return None


async def wait_for_background_indexing(
    repository_id: int,
    *,
    timeout: float | None = None,
) -> Any:
    """
    Awaits any active background indexing task for the given repository.
    When `timeout` is specified, shields the underlying task so timing out
    never cancels background code indexing.
    """
    task = _BACKGROUND_INDEX_TASKS.get(repository_id)
    if task is None:
        return None
    if task.done():
        return await task if not task.cancelled() else None
    if timeout is None:
        return await task
    try:
        return await asyncio.wait_for(asyncio.shield(task), timeout=max(0.0, timeout))
    except asyncio.TimeoutError:
        logger.info(
            "Timed out waiting %.1fs for background code indexing on repository %s; continuing.",
            timeout,
            repository_id,
        )
        return None


async def cancel_background_indexing_tasks() -> None:
    """Cancels and drains any running background code indexing tasks cleanly during shutdown."""
    active = [t for t in _BACKGROUND_INDEX_TASKS.values() if not t.done()]
    for task in active:
        task.cancel()
    if active:
        await asyncio.gather(*active, return_exceptions=True)
    _BACKGROUND_INDEX_TASKS.clear()
