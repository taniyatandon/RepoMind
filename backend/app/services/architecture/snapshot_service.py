import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import inspect as py_inspect
import logging
from typing import Any, Awaitable, Callable
import unicodedata
import httpx
from sqlalchemy import or_
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.config import settings
from app.database import SessionLocal
from app.models.architecture import (
    ArchitectureDiagram,
    ArchitectureEdge,
    ArchitectureNode,
    ArchitectureSnapshot,
)
from app.models.code_chunk import CodeChunk
from app.models.repository import Repository
from app.services.architecture.diff_engine import store_snapshot_diff_async
from app.services.architecture.extractor import FileExtractionResult, extract_file_architecture
from app.services.architecture.graph_builder import ArchitectureGraphData, build_architecture_graph
from app.services.architecture.mermaid_generator import GeneratedDiagram, generate_diagram_collection
from app.services.code_indexing_service import CodeIndexingService
from app.services.github_client import (
    GitHubAPIError,
    GitHubAuthError,
    GitHubClient,
    GitHubRateLimitError,
)


logger = logging.getLogger("repomind.architecture")

_DEFAULT_MAX_FILE_SIZE_BYTES = 250000
STALE_ANALYZING_SECONDS = 600
SNAPSHOT_DOWNLOAD_CONCURRENCY = 6
PROGRESS_DOWNLOAD_UPDATE_INTERVAL = 25
_IN_PROGRESS_REPOS: set[int] = set()
_REAL_GH_SESSION_FUNC = GitHubClient.session
_REAL_GH_GET_FILE_CONTENT = GitHubClient.get_file_content
_REAL_GH_GET_FILE_CONTENT_BYTES = GitHubClient.get_file_content_bytes


@dataclass(frozen=True, slots=True)
class _RepositoryDescriptor:
    """Lightweight detached repository descriptor usable without an active ORM session."""

    id: int
    owner: str | None
    name: str
    full_name: str


def _to_repository_descriptor(repository: Repository | _RepositoryDescriptor) -> _RepositoryDescriptor:
    return _RepositoryDescriptor(
        id=repository.id,
        owner=repository.owner,
        name=repository.name,
        full_name=repository.full_name,
    )


class ArchitectureAnalysisConflictError(Exception):
    """Raised when an architecture analysis is already in progress for the repository."""

_indexer_singleton: CodeIndexingService | None = None


def _get_code_indexer() -> CodeIndexingService:
    global _indexer_singleton
    if _indexer_singleton is None:
        _indexer_singleton = CodeIndexingService()
    return _indexer_singleton

_ARCHITECTURAL_CONFIG_FILES = {
    "package.json",
    "requirements.txt",
    "pyproject.toml",
    "docker-compose.yml",
    "docker-compose.yaml",
    "dockerfile",
    "schema.prisma",
}


_NON_CODE_DOC_EXTENSIONS = {".md", ".mdx", ".txt", ".rst"}
_NON_CODE_PREFIXES = ("issues/", "pull_requests/", "prs/")
_TEST_OR_FIXTURE_SEGMENTS = ("/tests/", "/test/", "/spec/", "/specs/", "/fixtures/", "/examples/", "/example/", "/tutorial/", "/tutorials/", "/benchmarks/")


def _is_test_or_example_path(path: str) -> bool:
    norm = "/" + path.replace("\\", "/").strip().lstrip("/").lower()
    if any(seg in norm for seg in _TEST_OR_FIXTURE_SEGMENTS):
        return True
    base = norm.rsplit("/", 1)[-1]
    return (
        base.startswith("test_")
        or ".test." in base
        or ".spec." in base
        or base.endswith("_test.py")
        or base.endswith("_test.go")
    )


@asynccontextmanager
async def _architecture_github_session(client: Any):
    """Enter real GitHubClient.session() for HTTP connection reuse while staying mock-safe."""
    session_method = getattr(client, "session", None)
    session_func = getattr(session_method, "__func__", None)
    if session_func is not None and session_func is _REAL_GH_SESSION_FUNC:
        async with session_method():
            yield True
        return
    yield False


async def _close_github_client(client: Any) -> None:
    """Safely close optional HTTP resources on GitHubClient or mocked clients."""
    aclose = getattr(client, "aclose", None)
    if callable(aclose):
        await aclose()
        return
    close = getattr(client, "close", None)
    if callable(close):
        res = close()
        if py_inspect.isawaitable(res):
            await res


def _compute_normalized_file_hash(content: str) -> str:
    """Compute a consistent SHA-256 digest matching CRLF->LF and outer whitespace normalization."""
    normalized = content.replace("\r\n", "\n").replace("\r", "\n").strip()
    return hashlib.sha256(normalized.encode("utf-8", errors="replace")).hexdigest()


def _find_text_overlap_len(acc: str, nxt: str) -> int:
    """Return longest suffix length of `acc` matching a prefix of `nxt` in O(len(nxt))."""
    max_k = min(len(acc), len(nxt))
    if max_k == 0:
        return 0
    if max_k >= 24:
        search_start = max(0, len(acc) - max_k)
        anchor = nxt[:24]
        idx = acc.rfind(anchor, search_start)
        while idx != -1:
            cand = len(acc) - idx
            if acc.endswith(nxt[:cand]):
                return cand
            if idx == 0:
                break
            idx = acc.rfind(anchor, search_start, idx + 23)
    for k in range(min(23, max_k), 0, -1):
        if acc.endswith(nxt[:k]):
            return k
    return 0


def _stitch_chunk_texts(
    file_chunks: list[tuple[int | None, int | None, str | None, str | None]],
    stored_hashes: set[str],
) -> tuple[str, str | None]:
    """
    Reconstruct full source file text from ordered chunks using character-overlap stitching.
    Returns (stitched_text, single_chunk_raw_text).
    """
    raw_segments = [c_text for _, _, c_text, _ in file_chunks if c_text is not None and c_text.strip()]
    if not raw_segments:
        return "", None
    if len(raw_segments) == 1:
        raw_only = raw_segments[0]
        return raw_only.strip(), raw_only

    acc = raw_segments[0].strip()
    had_zero_overlap_join = False
    zero_overlap_parts: list[str] = [acc]
    for raw_seg in raw_segments[1:]:
        nxt = raw_seg.strip()
        if not nxt:
            continue
        if nxt in acc[-max(len(nxt) + 64, 128) :]:
            continue
        overlap = _find_text_overlap_len(acc, nxt)
        if overlap > 0:
            acc = acc + nxt[overlap:]
            zero_overlap_parts[-1] = acc
        else:
            had_zero_overlap_join = True
            acc = acc + "\n" + nxt
            zero_overlap_parts.append(nxt)

    # When zero-overlap splits occurred across blank-line separators, also verify "\n\n" join against hash.
    if had_zero_overlap_join and len(stored_hashes) == 1:
        expected = next(iter(stored_hashes))
        if _compute_normalized_file_hash(acc) != expected:
            alt = "\n\n".join(zero_overlap_parts).strip()
            if _compute_normalized_file_hash(alt) == expected:
                return alt, None

    return acc.strip(), None


def _is_cached_hash_valid(
    reconstructed: str,
    stored_hashes: set[str],
    single_raw_content: str | None = None,
) -> bool:
    """Validate reconstructed cached code against recorded CodeChunk.file_hash digests."""
    if not stored_hashes:
        return True
    if len(stored_hashes) > 1:
        return False
    expected = next(iter(stored_hashes))
    if _compute_normalized_file_hash(reconstructed) == expected:
        return True
    nfc_norm = unicodedata.normalize(
        "NFC",
        reconstructed.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n"),
    ).strip()
    if hashlib.sha256(nfc_norm.encode("utf-8", errors="replace")).hexdigest() == expected:
        return True
    if single_raw_content is not None:
        if hashlib.sha256(single_raw_content.encode("utf-8", errors="replace")).hexdigest() == expected:
            return True
        raw_lf = single_raw_content.replace("\r\n", "\n").replace("\r", "\n")
        if hashlib.sha256(raw_lf.encode("utf-8", errors="replace")).hexdigest() == expected:
            return True
    return False


def _build_progress_payload(
    *,
    stage: str,
    message: str,
    files_total: int = 0,
    files_completed: int = 0,
    cache_hits: int = 0,
    files_to_download: int = 0,
) -> dict[str, Any]:
    return {
        "stage": stage,
        "message": message,
        "files_total": int(files_total),
        "files_completed": int(files_completed),
        "cache_hits": int(cache_hits),
        "files_to_download": int(files_to_download),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def _is_eligible_code_chunk(path: str | None, source_type: str | None) -> bool:
    """Return True only for genuine source/config code chunks, excluding issue/PR markdown documents."""
    if not path:
        return False
    norm = path.replace("\\", "/").strip().lstrip("/")
    lower = norm.lower()
    if any(lower.startswith(prefix) for prefix in _NON_CODE_PREFIXES):
        return False
    if source_type is not None and source_type != "code":
        return False
    ext = ("." + lower.rsplit(".", 1)[-1]) if "." in lower.rsplit("/", 1)[-1] else ""
    if ext in _NON_CODE_DOC_EXTENSIONS:
        return False
    return _is_architecture_relevant_path(norm)


def _is_architecture_relevant_path(path: str) -> bool:
    norm = path.replace("\\", "/").strip().lstrip("/")
    lower = norm.lower()
    if any(lower.startswith(prefix) for prefix in _NON_CODE_PREFIXES):
        return False
    indexer = _get_code_indexer()
    if indexer.is_excluded_path(norm):
        return False
    basename = lower.rsplit("/", 1)[-1]
    ext = ("." + basename.rsplit(".", 1)[-1]) if "." in basename else ""
    if ext in _NON_CODE_DOC_EXTENSIONS:
        return False
    if basename in _ARCHITECTURAL_CONFIG_FILES or lower.endswith((".sql", ".prisma")):
        return True
    return indexer.is_supported_language(norm)


def _architecture_file_priority(path: str, repo_name: str) -> tuple[int, str]:
    indexer = _get_code_indexer()
    base_tier = indexer.file_priority(path, repo_name)
    lower = path.lower().replace("\\", "/")
    basename = lower.rsplit("/", 1)[-1]
    score = (6 - base_tier) * 10
    if any(k in lower for k in ("router", "route", "model", "schema", "database", "service", "main.", "app.")):
        score += 15
    if basename in _ARCHITECTURAL_CONFIG_FILES or lower.endswith((".sql", ".prisma")):
        score += 12
    if "frontend/" in lower or "src/components/" in lower:
        score += 5
    return (score, lower)


def _looks_like_source_code(file_path: str, content: str) -> bool:
    """Validate that legacy source_type IS NULL chunk content matches source/config code rather than prose."""
    stripped = (content or "").strip()
    if not stripped:
        return False
    lower_fp = file_path.lower()
    if any(lower_fp.endswith(ext) for ext in (".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".go", ".rs", ".java", ".sql", ".prisma")):
        code_markers = (
            "def ", "class ", "import ", "from ", "export ", "function ",
            "const ", "let ", "var ", "interface ", "type ", "package ",
            "func ", "struct ", "fn ", "pub ", "CREATE TABLE", "ALTER TABLE",
            "model ", "return ", "@", "{", "}", ";", "=>",
        )
        return any(m in stripped for m in code_markers)
    # Config/JSON/YAML/Dockerfiles
    return any(tok in stripped for tok in (":", "{", "=", "FROM "))


def _load_cached_code_chunks_with_meta(
    db: Session, repository_id: int
) -> tuple[dict[str, str], dict[str, str]]:
    """
    Assemble validated source files from genuine code CodeChunk records via narrow projection.
    Returns (reconstructed_files_by_path, blob_shas_by_path).
    """
    rows = (
        db.query(
            CodeChunk.file_path,
            CodeChunk.start_line,
            CodeChunk.end_line,
            CodeChunk.content,
            CodeChunk.source_type,
            CodeChunk.file_hash,
            CodeChunk.commit_sha,
        )
        .filter(
            CodeChunk.repository_id == repository_id,
            or_(CodeChunk.source_type == "code", CodeChunk.source_type.is_(None)),
        )
        .order_by(CodeChunk.file_path.asc(), CodeChunk.start_line.asc(), CodeChunk.id.asc())
        .all()
    )
    by_file: dict[str, list[tuple[int | None, int | None, str | None, str | None]]] = {}
    hashes_by_file: dict[str, set[str]] = {}
    shas_by_file: dict[str, set[str]] = {}

    for file_path, start_line, end_line, content, source_type, file_hash, commit_sha in rows:
        if not _is_eligible_code_chunk(file_path, source_type):
            continue
        norm_fp = str(file_path).replace("\\", "/").lstrip("/")
        by_file.setdefault(norm_fp, []).append((start_line, end_line, content, source_type))
        if isinstance(file_hash, str) and file_hash.strip():
            hashes_by_file.setdefault(norm_fp, set()).add(file_hash.strip())
        if isinstance(commit_sha, str) and commit_sha.strip():
            shas_by_file.setdefault(norm_fp, set()).add(commit_sha.strip())

    reconstructed: dict[str, str] = {}
    blob_shas: dict[str, str] = {}
    for fp, file_chunks in by_file.items():
        stored_hashes = hashes_by_file.get(fp, set())
        stored_shas = shas_by_file.get(fp, set())
        text, single_raw = _stitch_chunk_texts(file_chunks, stored_hashes)
        if not text:
            continue
        saw_legacy_null = any(st is None for _, _, _, st in file_chunks)
        if saw_legacy_null and not _looks_like_source_code(fp, text):
            continue
        if len(stored_shas) > 1 or not _is_cached_hash_valid(text, stored_hashes, single_raw_content=single_raw):
            logger.warning(
                "Skipping incomplete or hash-mismatched cached chunks for '%s' (repo_id=%s); will refresh if remote available.",
                fp,
                repository_id,
            )
            continue
        reconstructed[fp] = text
        if len(stored_shas) == 1:
            blob_shas[fp] = next(iter(stored_shas))
    return reconstructed, blob_shas


def _load_cached_code_chunks(db: Session, repository_id: int) -> dict[str, str]:
    """Assemble validated source files from genuine code CodeChunk records via narrow column projection."""
    cached_files, _ = _load_cached_code_chunks_with_meta(db, repository_id)
    return cached_files


def _prefer_non_test_paths(paths: list[str]) -> list[str]:
    """Exclude unit tests/examples from architecture extraction when production source files exist."""
    prod_paths = [p for p in paths if not _is_test_or_example_path(p)]
    return prod_paths if prod_paths else paths


def _decode_github_bytes(content_bytes: bytes) -> str:
    try:
        return content_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return content_bytes.decode("latin-1", errors="replace")


async def _download_files_bounded(
    client: Any,
    owner: str,
    repo_name: str,
    default_branch: str,
    missing_items: list[dict[str, Any]],
    *,
    concurrency: int = SNAPSHOT_DOWNLOAD_CONCURRENCY,
    on_progress: Callable[[int], Awaitable[None]] | None = None,
) -> tuple[dict[str, str], list[str], str | None]:
    """
    Download missing repository files in priority order using bounded concurrency
    and shared HTTP client pooling. Cancels remaining tasks immediately on fatal
    rate-limit or authentication errors.
    """
    if not missing_items:
        return {}, [], None

    use_real_bytes = (
        getattr(getattr(client, "get_file_content", None), "__func__", None)
        is _REAL_GH_GET_FILE_CONTENT
        and getattr(getattr(client, "get_file_content_bytes", None), "__func__", None)
        is _REAL_GH_GET_FILE_CONTENT_BYTES
    )
    shared_http_client: httpx.AsyncClient | None = None
    if use_real_bytes and getattr(client, "_session_depth", 0) > 0:
        async with client._acquire_client(timeout=25.0) as acquired:
            shared_http_client = acquired

    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    for item in missing_items:
        queue.put_nowait(item)

    downloaded: dict[str, str] = {}
    failed_paths: list[str] = []
    first_error: str | None = None
    completed_downloads = 0
    stop_event = asyncio.Event()
    worker_count = max(1, min(concurrency, len(missing_items)))

    async def _worker() -> None:
        nonlocal first_error, completed_downloads
        while not stop_event.is_set():
            try:
                item = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            path = item["path"]
            try:
                if use_real_bytes:
                    content_bytes, err_reason = await client.get_file_content_bytes(
                        owner,
                        repo_name,
                        path,
                        ref=default_branch,
                        client=shared_http_client,
                    )
                    if err_reason == "http_status_429":
                        raise GitHubRateLimitError(
                            "GitHub API rate limit exceeded. Please configure GITHUB_TOKEN in .env or try again later.",
                            status_code=429,
                        )
                    if err_reason == "auth_or_rate_limit":
                        raise GitHubRateLimitError(
                            "GitHub API rate limit or authentication restriction encountered while downloading files.",
                            status_code=403,
                        )
                    if content_bytes is not None:
                        text_val = _decode_github_bytes(content_bytes)
                        if text_val:
                            downloaded[path] = text_val
                    elif err_reason:
                        failed_paths.append(path)
                        if not first_error:
                            first_error = err_reason
                else:
                    text_val = await client.get_file_content(
                        owner,
                        repo_name,
                        path,
                        ref=default_branch,
                    )
                    if text_val:
                        downloaded[path] = text_val
                    else:
                        failed_paths.append(path)
            except (asyncio.CancelledError, GitHubRateLimitError, GitHubAuthError):
                stop_event.set()
                raise
            except GitHubAPIError as api_err:
                if api_err.status_code == 401:
                    stop_event.set()
                    raise GitHubAuthError(api_err.message, status_code=401) from api_err
                if api_err.status_code in (403, 429):
                    stop_event.set()
                    raise GitHubRateLimitError(api_err.message, status_code=api_err.status_code) from api_err
                failed_paths.append(path)
                if not first_error:
                    first_error = str(api_err)
                logger.warning("Failed downloading '%s' for %s/%s: %s", path, owner, repo_name, api_err)
            except httpx.HTTPStatusError as http_err:
                code = http_err.response.status_code if http_err.response is not None else 500
                if code == 401:
                    stop_event.set()
                    raise GitHubAuthError("GitHub authentication failed.", status_code=401) from http_err
                if code in (403, 429):
                    stop_event.set()
                    raise GitHubRateLimitError("GitHub API rate limit exceeded.", status_code=code) from http_err
                failed_paths.append(path)
                if not first_error:
                    first_error = str(http_err)
                logger.warning("HTTP error downloading '%s' for %s/%s: %s", path, owner, repo_name, http_err)
            except Exception as file_err:
                failed_paths.append(path)
                if not first_error:
                    first_error = str(file_err)
                logger.warning("Error downloading '%s' for %s/%s: %s", path, owner, repo_name, file_err)
            finally:
                queue.task_done()

            completed_downloads += 1
            if on_progress is not None:
                await on_progress(completed_downloads)

    workers = [asyncio.create_task(_worker()) for _ in range(worker_count)]
    try:
        await asyncio.gather(*workers)
    except BaseException:
        stop_event.set()
        for worker in workers:
            if not worker.done():
                worker.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        raise

    ordered = {
        item["path"]: downloaded[item["path"]]
        for item in missing_items
        if item["path"] in downloaded
    }
    return ordered, failed_paths, first_error


async def _collect_repository_files(
    db: Session | None,
    repository: Repository | _RepositoryDescriptor,
    max_files: int,
    github_token: str | None = None,
    file_contents_override: dict[str, str] | None = None,
    *,
    cached_files_override: tuple[dict[str, str], dict[str, str]] | None = None,
    repo_meta_override: dict[str, Any] | None = None,
    download_concurrency: int = SNAPSHOT_DOWNLOAD_CONCURRENCY,
    progress_callback: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    collection_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, str], str | None, str | None, dict[str, str]]:
    """
    Collect repository source/config files up to max_files.
    Returns (file_contents, commit_sha, commit_message, file_hashes).
    """
    if file_contents_override is not None:
        relevant = _prefer_non_test_paths(
            [p for p in file_contents_override.keys() if _is_architecture_relevant_path(p)]
        )
        selected_paths = sorted(
            relevant,
            key=lambda p: _architecture_file_priority(p, repository.name),
            reverse=True,
        )[:max_files]
        contents = {p: file_contents_override[p] for p in selected_paths}
        hashes = {p: _compute_normalized_file_hash(c) for p, c in contents.items()}
        if collection_meta is not None:
            collection_meta.update({"cache_hits": 0, "downloaded": len(contents), "download_failures": 0})
        return contents, None, None, hashes

    if cached_files_override is not None:
        cached_files, cached_blob_shas = cached_files_override
    elif db is not None:
        cached_files, cached_blob_shas = _load_cached_code_chunks_with_meta(db, repository.id)
    else:
        cached_files, cached_blob_shas = {}, {}

    commit_sha: str | None = None
    commit_message: str | None = None
    contents: dict[str, str] = {}
    cache_hits = 0
    downloaded_count = 0
    download_failures = 0

    if repository.owner and repository.name:
        client = GitHubClient(token=github_token)
        used_real_session = False
        try:
            async with _architecture_github_session(client) as session_active:
                used_real_session = session_active
                repo_meta = repo_meta_override
                if not isinstance(repo_meta, dict) or not repo_meta.get("default_branch"):
                    repo_meta = await client.get_repository(repository.owner, repository.name)
                default_branch = (repo_meta or {}).get("default_branch") or "main"
                tree_meta = await client.get_repository_tree_with_metadata(
                    repository.owner, repository.name, default_branch=default_branch
                )
                commit_sha = tree_meta.get("sha")
                resolved_branch = tree_meta.get("branch") or default_branch
                tree_entries = tree_meta.get("tree") or []

                all_candidates = [
                    item
                    for item in tree_entries
                    if item.get("type") == "blob"
                    and item.get("path")
                    and (item.get("size") or 0) <= getattr(settings, "MAX_FILE_SIZE_BYTES", _DEFAULT_MAX_FILE_SIZE_BYTES)
                    and _is_architecture_relevant_path(item["path"])
                ]
                prod_candidates = [item for item in all_candidates if not _is_test_or_example_path(item["path"])]
                candidates = prod_candidates if prod_candidates else all_candidates
                candidates.sort(
                    key=lambda item: _architecture_file_priority(item["path"], repository.name),
                    reverse=True,
                )
                selected = candidates[:max_files]

                cached_selected: dict[str, str] = {}
                missing_items: list[dict[str, Any]] = []
                for item in selected:
                    path = item["path"]
                    norm_path = str(path).replace("\\", "/").lstrip("/")
                    cached_text = cached_files.get(path) or cached_files.get(norm_path)
                    tree_sha = item.get("sha")
                    cached_sha = cached_blob_shas.get(norm_path)
                    is_stale = bool(tree_sha and cached_sha and tree_sha != cached_sha)
                    if cached_text is not None and not is_stale:
                        cached_selected[path] = cached_text
                    else:
                        missing_items.append(item)

                cache_hits = len(cached_selected)
                total_planned = len(selected)
                if progress_callback is not None:
                    await progress_callback(
                        _build_progress_payload(
                            stage="downloading_files" if missing_items else "analyzing_ast",
                            message=(
                                f"Fetching {len(missing_items)} files ({cache_hits} cached)..."
                                if missing_items
                                else f"Reused {cache_hits} cached files; building architecture graph..."
                            ),
                            files_total=total_planned,
                            files_completed=cache_hits,
                            cache_hits=cache_hits,
                            files_to_download=len(missing_items),
                        )
                    )

                last_reported_bucket = 0

                async def _on_download_progress(done_cnt: int) -> None:
                    nonlocal last_reported_bucket
                    if progress_callback is None or not missing_items:
                        return
                    if (
                        done_cnt - last_reported_bucket >= PROGRESS_DOWNLOAD_UPDATE_INTERVAL
                        or done_cnt == len(missing_items)
                    ):
                        last_reported_bucket = done_cnt
                        await progress_callback(
                            _build_progress_payload(
                                stage="downloading_files",
                                message=f"Downloaded {done_cnt}/{len(missing_items)} uncached files ({cache_hits} cached)...",
                                files_total=total_planned,
                                files_completed=cache_hits + done_cnt,
                                cache_hits=cache_hits,
                                files_to_download=len(missing_items),
                            )
                        )

                downloaded_map, failed_paths, first_dl_err = await _download_files_bounded(
                    client,
                    repository.owner,
                    repository.name,
                    resolved_branch,
                    missing_items,
                    concurrency=download_concurrency,
                    on_progress=_on_download_progress if progress_callback is not None else None,
                )
                downloaded_count = len(downloaded_map)
                download_failures = len(failed_paths)

                for item in selected:
                    path = item["path"]
                    if path in cached_selected:
                        contents[path] = cached_selected[path]
                    elif path in downloaded_map:
                        contents[path] = downloaded_map[path]

                if collection_meta is not None:
                    collection_meta.update(
                        {
                            "cache_hits": cache_hits,
                            "downloaded": downloaded_count,
                            "download_failures": download_failures,
                            "github_error": first_dl_err,
                        }
                    )
        except (GitHubRateLimitError, GitHubAuthError):
            raise
        except Exception as exc:
            if collection_meta is not None:
                collection_meta["github_error"] = str(exc)
            logger.warning(
                "GitHub fetch failed during architecture snapshot for %s, falling back to cached chunks: %s",
                repository.full_name,
                exc,
            )
        finally:
            if not used_real_session:
                await _close_github_client(client)

    if not contents and cached_files:
        eligible_cached_keys = _prefer_non_test_paths(list(cached_files.keys()))
        ranked_cached = sorted(
            eligible_cached_keys,
            key=lambda p: _architecture_file_priority(p, repository.name),
            reverse=True,
        )[:max_files]
        contents = {p: cached_files[p] for p in ranked_cached}
        cache_hits = len(contents)
        if collection_meta is not None:
            collection_meta.update(
                {
                    "cache_hits": cache_hits,
                    "downloaded": downloaded_count,
                    "download_failures": download_failures,
                }
            )

    hashes = {p: _compute_normalized_file_hash(c) for p, c in contents.items()}
    return contents, commit_sha, commit_message, hashes


def get_latest_completed_snapshot(db: Session, repository_id: int) -> ArchitectureSnapshot | None:
    return (
        db.query(ArchitectureSnapshot)
        .filter(
            ArchitectureSnapshot.repository_id == repository_id,
            ArchitectureSnapshot.status == "completed",
        )
        .order_by(ArchitectureSnapshot.version.desc(), ArchitectureSnapshot.id.desc())
        .first()
    )


def graph_from_snapshot(db: Session, snapshot: ArchitectureSnapshot) -> ArchitectureGraphData:
    """Reconstruct in-memory ArchitectureGraphData from persisted ArchitectureNode & ArchitectureEdge rows."""
    from app.services.architecture.graph_builder import GraphEdge, GraphNode

    db_nodes = db.query(ArchitectureNode).filter(ArchitectureNode.snapshot_id == snapshot.id).all()
    db_edges = db.query(ArchitectureEdge).filter(ArchitectureEdge.snapshot_id == snapshot.id).all()

    nodes = [
        GraphNode(
            stable_id=n.stable_id,
            mermaid_id=n.mermaid_id,
            node_type=n.node_type,
            name=n.name,
            module=n.module,
            file_path=n.file_path,
            start_line=n.start_line,
            end_line=n.end_line,
            language=n.language,
            description=n.description,
            responsibility=n.responsibility,
            signature=n.signature,
            extraction_method=n.extraction_method,
            verification_status=n.verification_status,
            confidence=n.confidence,
            attributes=dict(n.attributes or {}),
        )
        for n in db_nodes
    ]
    edges = [
        GraphEdge(
            stable_id=e.stable_id,
            source_node_id=e.source_node_id,
            target_node_id=e.target_node_id,
            edge_type=e.edge_type,
            label=e.label,
            file_path=e.file_path,
            start_line=e.start_line,
            end_line=e.end_line,
            extraction_method=e.extraction_method,
            verification_status=e.verification_status,
            confidence=e.confidence,
            edge_metadata=dict(e.edge_metadata or {}),
        )
        for e in db_edges
    ]
    return ArchitectureGraphData(
        nodes=nodes,
        edges=edges,
        files_analyzed=snapshot.files_analyzed,
        files_unparsed=snapshot.files_unparsed,
        unparsed_files=list(snapshot.unparsed_files or []),
        languages_detected=list(snapshot.languages_detected or []),
        coverage_summary=dict(snapshot.coverage_summary or {}),
    )


def _parse_progress_updated_at(row: ArchitectureSnapshot) -> datetime | None:
    cov = row.coverage_summary if isinstance(row.coverage_summary, dict) else {}
    prog = cov.get("progress") if isinstance(cov, dict) else None
    raw_ts = prog.get("updated_at") if isinstance(prog, dict) else None
    if isinstance(raw_ts, str) and raw_ts.strip():
        try:
            dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    created = row.created_at
    if created is not None and created.tzinfo is None:
        return created.replace(tzinfo=timezone.utc)
    return created


def _recover_stale_analyzing_snapshots(db: Session, repository_id: int) -> bool:
    """
    Recover stale `pending`/`analyzing` snapshots older than STALE_ANALYZING_SECONDS without altering valid completed ones.
    Returns True if an active (non-stale) analysis is still in progress in the database.
    """
    active_rows = (
        db.query(ArchitectureSnapshot)
        .filter(
            ArchitectureSnapshot.repository_id == repository_id,
            ArchitectureSnapshot.status.in_(["pending", "analyzing"]),
        )
        .all()
    )
    now = datetime.now(timezone.utc)
    is_live_in_process = repository_id in _IN_PROGRESS_REPOS
    has_live_active = False
    recovered_any = False
    for row in active_rows:
        if is_live_in_process:
            has_live_active = True
            continue
        last_seen = _parse_progress_updated_at(row)
        age_seconds = (now - last_seen).total_seconds() if last_seen else STALE_ANALYZING_SECONDS + 1
        if age_seconds >= STALE_ANALYZING_SECONDS:
            row.status = "failed"
            row.error_message = "Recovered stale in-progress architecture snapshot after timeout."
            row.completed_at = now
            recovered_any = True
        else:
            has_live_active = True
    if recovered_any:
        db.commit()
    return has_live_active or is_live_in_process


def _compute_architecture_cpu(
    contents: dict[str, str],
    repo_full_name: str,
    generate_diagrams: bool,
) -> tuple[ArchitectureGraphData, list[GeneratedDiagram]]:
    """Pure CPU extraction, graph construction, and diagram generation safe for asyncio.to_thread."""
    extractions: list[FileExtractionResult] = [
        extract_file_architecture(path, text) for path, text in contents.items()
    ]
    built_graph = build_architecture_graph(extractions)
    built_diagrams: list[GeneratedDiagram] = []
    if generate_diagrams:
        built_diagrams = generate_diagram_collection(
            graph=built_graph,
            repo_full_name=repo_full_name,
        )
    return built_graph, built_diagrams


async def _call_collect_repository_files(
    *,
    db: Session | None,
    repository: Any,
    max_files: int,
    github_token: str | None,
    file_contents_override: dict[str, str] | None,
    cached_files_override: tuple[dict[str, str], dict[str, str]] | None,
    repo_meta_override: dict[str, Any] | None,
    progress_callback: Callable[[dict[str, Any]], Awaitable[None]] | None,
    collection_meta: dict[str, Any],
) -> tuple[dict[str, str], str | None, str | None, dict[str, str]]:
    """Invoke _collect_repository_files while staying compatible with minimal test doubles."""
    collect_fn = _collect_repository_files
    kwargs: dict[str, Any] = {
        "db": db,
        "repository": repository,
        "max_files": max_files,
        "github_token": github_token,
        "file_contents_override": file_contents_override,
    }
    optional_kwargs = {
        "cached_files_override": cached_files_override,
        "repo_meta_override": repo_meta_override,
        "download_concurrency": SNAPSHOT_DOWNLOAD_CONCURRENCY,
        "progress_callback": progress_callback,
        "collection_meta": collection_meta,
    }
    try:
        sig = py_inspect.signature(collect_fn)
        accepts_varkw = any(
            p.kind == py_inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        for k, v in optional_kwargs.items():
            if accepts_varkw or k in sig.parameters:
                kwargs[k] = v
    except (TypeError, ValueError):
        pass
    return await collect_fn(**kwargs)


def _persist_completed_snapshot(
    db: Session,
    repository_id: int,
    snap: ArchitectureSnapshot,
    graph: ArchitectureGraphData,
    diagram_collection: list[GeneratedDiagram],
    *,
    commit_sha: str | None,
    commit_message: str | None,
    file_hashes: dict[str, str],
    collection_meta: dict[str, Any],
) -> None:
    """Persist extracted nodes, edges, diagrams, and final snapshot metadata in one transaction."""
    snap.commit_sha = commit_sha
    snap.commit_message = commit_message
    snap.file_hashes = file_hashes

    node_rows = [
        ArchitectureNode(
            snapshot_id=snap.id,
            repository_id=repository_id,
            stable_id=n.stable_id,
            mermaid_id=n.mermaid_id,
            node_type=n.node_type,
            name=n.name[:255],
            module=n.module,
            file_path=n.file_path,
            start_line=n.start_line,
            end_line=n.end_line,
            language=n.language,
            description=n.description,
            responsibility=n.responsibility,
            signature=n.signature,
            extraction_method=n.extraction_method,
            verification_status=n.verification_status,
            confidence=n.confidence,
            attributes=n.attributes,
        )
        for n in graph.nodes
    ]
    edge_rows = [
        ArchitectureEdge(
            snapshot_id=snap.id,
            repository_id=repository_id,
            stable_id=e.stable_id,
            source_node_id=e.source_node_id,
            target_node_id=e.target_node_id,
            edge_type=e.edge_type,
            label=e.label,
            file_path=e.file_path,
            start_line=e.start_line,
            end_line=e.end_line,
            extraction_method=e.extraction_method,
            verification_status=e.verification_status,
            confidence=e.confidence,
            edge_metadata=e.edge_metadata,
        )
        for e in graph.edges
    ]
    diagram_rows = [
        ArchitectureDiagram(
            repository_id=repository_id,
            snapshot_id=snap.id,
            diagram_type=d.diagram_type,
            title=d.title[:255],
            description=d.description,
            scope=d.scope,
            mermaid_code=d.mermaid_code,
            is_custom=d.is_custom,
            is_valid=d.is_valid,
            validation_status=d.validation_status,
            validation_errors=d.validation_errors,
            repair_attempts=d.repair_attempts,
            node_mapping=d.node_mapping,
            citations=d.citations,
            provider_info=d.provider_info,
        )
        for d in diagram_collection
    ]
    if node_rows:
        db.add_all(node_rows)
    if edge_rows:
        db.add_all(edge_rows)
    if diagram_rows:
        db.add_all(diagram_rows)

    cov = dict(graph.coverage_summary or {})
    cache_hits = int(collection_meta.get("cache_hits", 0))
    dl_count = int(collection_meta.get("downloaded", max(0, graph.files_analyzed - cache_hits)))
    dl_fail = int(collection_meta.get("download_failures", 0))
    cov["progress"] = _build_progress_payload(
        stage="completed",
        message=(
            f"Completed {graph.files_analyzed} files "
            f"({len(graph.nodes)} nodes, {len(diagram_collection)} diagrams)."
        ),
        files_total=graph.files_analyzed,
        files_completed=graph.files_analyzed,
        cache_hits=cache_hits,
        files_to_download=dl_count,
    )
    if cache_hits or dl_count or dl_fail:
        cov["download_stats"] = {
            "cache_hits": cache_hits,
            "downloaded": dl_count,
            "download_failures": dl_fail,
        }

    snap.files_analyzed = graph.files_analyzed
    snap.files_unparsed = graph.files_unparsed
    snap.unparsed_files = graph.unparsed_files
    snap.languages_detected = graph.languages_detected
    snap.coverage_summary = cov
    snap.summary = (
        f"Analyzed {graph.files_analyzed} files across {', '.join(graph.languages_detected) or 'detected modules'}: "
        f"{len(graph.nodes)} nodes, {len(graph.edges)} edges, {len(diagram_collection)} diagrams."
    )
    snap.status = "completed"
    snap.completed_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(snap)


def _mark_snapshot_failed(
    db: Session,
    snap_id: int,
    error_message: str,
    *,
    commit_sha: str | None = None,
    commit_message: str | None = None,
) -> ArchitectureSnapshot | None:
    failed = db.query(ArchitectureSnapshot).filter(ArchitectureSnapshot.id == snap_id).first()
    if not failed:
        return None
    failed.status = "failed"
    if commit_sha is not None:
        failed.commit_sha = commit_sha
    if commit_message is not None:
        failed.commit_message = commit_message
    failed.error_message = error_message[:1000]
    failed.completed_at = datetime.now(timezone.utc)
    cov = dict(failed.coverage_summary or {})
    prev_prog = dict(cov.get("progress") or {})
    cov["progress"] = _build_progress_payload(
        stage="failed",
        message=failed.error_message or "Architecture analysis failed.",
        files_total=int(prev_prog.get("files_total") or 0),
        files_completed=int(prev_prog.get("files_completed") or 0),
        cache_hits=int(prev_prog.get("cache_hits") or 0),
        files_to_download=int(prev_prog.get("files_to_download") or 0),
    )
    failed.coverage_summary = cov
    db.commit()
    db.refresh(failed)
    return failed


def _update_snapshot_progress_row(db: Session, snap_id: int, progress_payload: dict[str, Any]) -> None:
    snap_row = db.query(ArchitectureSnapshot).filter(ArchitectureSnapshot.id == snap_id).first()
    if not snap_row or snap_row.status != "analyzing":
        return
    cov = dict(snap_row.coverage_summary or {})
    cov["progress"] = progress_payload
    snap_row.coverage_summary = cov
    if progress_payload.get("files_completed") is not None:
        snap_row.files_analyzed = int(progress_payload["files_completed"])
    db.commit()


async def analyze_repository_architecture(
    db: Session | None,
    repository: Repository | int,
    force_refresh: bool = False,
    generate_diagrams: bool = True,
    max_files: int | None = None,
    github_token: str | None = None,
    file_contents_override: dict[str, str] | None = None,
    git_renames: dict[str, str] | None = None,
    *,
    bind: Any | None = None,
    repo_meta_override: dict[str, Any] | None = None,
) -> ArchitectureSnapshot:
    """
    Analyze a repository, persist a versioned ArchitectureSnapshot + nodes/edges + diagram collection,
    and diff against the previous completed snapshot.

    When `db` is None, runs with short-lived isolated DB sessions so long GitHub downloads and
    CPU graph computation never hold an open SQLAlchemy session or ingestion transaction.
    """
    isolated_mode = db is None
    session_factory = (
        sessionmaker(autocommit=False, autoflush=False, bind=bind)
        if bind is not None
        else SessionLocal
    )

    repo_id_lookup = repository if isinstance(repository, int) else repository.id
    file_limit = max_files or settings.ARCHITECTURE_MAX_FILES
    snap_id: int | None = None
    previous_completed_id: int | None = None
    previous_completed_hashes: dict[str, str] | None = None
    cached_override: tuple[dict[str, str], dict[str, str]] | None = None
    repo_desc: _RepositoryDescriptor | None = None
    repo_obj: Repository | None = None if isinstance(repository, int) else repository

    # Phase 1: Check conflicts, load cached chunks (when isolated), and claim 'analyzing' snapshot row.
    init_db = db if not isolated_mode else session_factory()
    try:
        assert init_db is not None
        if isinstance(repository, int) or isolated_mode:
            repo_obj = init_db.query(Repository).filter(Repository.id == repo_id_lookup).first()
            if not repo_obj:
                raise ValueError(f"Repository {repo_id_lookup} not found for architecture analysis.")
        repo_desc = _to_repository_descriptor(repo_obj)

        if _recover_stale_analyzing_snapshots(init_db, repo_desc.id):
            raise ArchitectureAnalysisConflictError(
                f"Architecture analysis is already in progress for repository '{repo_desc.full_name}'."
            )

        _IN_PROGRESS_REPOS.add(repo_desc.id)
        prev_row = get_latest_completed_snapshot(init_db, repo_desc.id)
        if prev_row is not None:
            previous_completed_id = prev_row.id
            previous_completed_hashes = dict(prev_row.file_hashes or {})

        latest_any = (
            init_db.query(ArchitectureSnapshot)
            .filter(ArchitectureSnapshot.repository_id == repo_desc.id)
            .order_by(ArchitectureSnapshot.version.desc())
            .first()
        )
        next_version = (latest_any.version + 1) if latest_any else 1

        snap = ArchitectureSnapshot(
            repository_id=repo_desc.id,
            version=next_version,
            status="analyzing",
            coverage_summary={
                "progress": _build_progress_payload(
                    stage="collecting_files",
                    message="Inspecting repository tree and cached code chunks...",
                )
            },
            created_at=datetime.now(timezone.utc),
        )
        init_db.add(snap)
        try:
            init_db.commit()
            init_db.refresh(snap)
            snap_id = snap.id
        except IntegrityError:
            init_db.rollback()
            raise ArchitectureAnalysisConflictError(
                f"Concurrent architecture snapshot conflict for repository '{repo_desc.full_name}'."
            )

        if isolated_mode and file_contents_override is None:
            cached_override = _load_cached_code_chunks_with_meta(init_db, repo_desc.id)
    except Exception:
        if isolated_mode:
            init_db.rollback()
        if repo_desc is not None and snap_id is None:
            _IN_PROGRESS_REPOS.discard(repo_desc.id)
        raise
    finally:
        if isolated_mode and init_db is not None:
            init_db.close()

    assert repo_desc is not None and snap_id is not None
    progress_lock = asyncio.Lock()

    async def _report_progress(payload: dict[str, Any]) -> None:
        async with progress_lock:
            if isolated_mode:
                prog_db = session_factory()
                try:
                    _update_snapshot_progress_row(prog_db, snap_id, payload)
                except Exception:
                    prog_db.rollback()
                finally:
                    prog_db.close()
            else:
                assert db is not None
                try:
                    _update_snapshot_progress_row(db, snap_id, payload)
                except Exception:
                    db.rollback()

    def _return_previous_completed(session: Session) -> ArchitectureSnapshot | None:
        if previous_completed_id is None:
            return None
        prev = session.query(ArchitectureSnapshot).filter(ArchitectureSnapshot.id == previous_completed_id).first()
        if prev is not None and isolated_mode:
            session.expunge(prev)
        return prev

    try:
        # Phase 2: Collect files (network + cache) with no open DB transaction.
        collection_meta: dict[str, Any] = {}
        collect_repo_arg: Any = repo_desc if isolated_mode else repo_obj
        contents, commit_sha, commit_message, file_hashes = await _call_collect_repository_files(
            db=None if isolated_mode else db,
            repository=collect_repo_arg,
            max_files=file_limit,
            github_token=github_token,
            file_contents_override=file_contents_override,
            cached_files_override=cached_override,
            repo_meta_override=repo_meta_override,
            progress_callback=_report_progress,
            collection_meta=collection_meta,
        )

        # Short-circuit cleanly when normalized file hashes match the last completed snapshot
        if (
            not force_refresh
            and previous_completed_id is not None
            and previous_completed_hashes == file_hashes
            and file_hashes
        ):
            reuse_db = db if not isolated_mode else session_factory()
            try:
                draft = reuse_db.query(ArchitectureSnapshot).filter(ArchitectureSnapshot.id == snap_id).first()
                if draft is not None:
                    reuse_db.delete(draft)
                    reuse_db.commit()
                reused_prev = _return_previous_completed(reuse_db)
                if reused_prev is not None:
                    return reused_prev
            finally:
                if isolated_mode:
                    reuse_db.close()

        if not contents:
            gh_err = collection_meta.get("github_error")
            empty_msg = (
                f"No analyzable repository source files could be loaded from GitHub or indexed chunks ({gh_err})."
                if gh_err
                else "No analyzable repository source files could be loaded from GitHub or indexed chunks."
            )
            fail_db = db if not isolated_mode else session_factory()
            try:
                failed_snap = _mark_snapshot_failed(
                    fail_db,
                    snap_id,
                    empty_msg,
                    commit_sha=commit_sha,
                    commit_message=commit_message,
                )
                prev_snap = _return_previous_completed(fail_db)
                if prev_snap is not None:
                    return prev_snap
                assert failed_snap is not None
                if isolated_mode:
                    fail_db.expunge(failed_snap)
                return failed_snap
            finally:
                if isolated_mode:
                    fail_db.close()

        await _report_progress(
            _build_progress_payload(
                stage="analyzing_ast",
                message=f"Extracting AST entities and building diagrams for {len(contents)} files...",
                files_total=len(contents),
                files_completed=len(contents),
                cache_hits=int(collection_meta.get("cache_hits", 0)),
                files_to_download=int(collection_meta.get("downloaded", 0)),
            )
        )

        # Phase 3: Offload CPU AST parsing, graph building, and Mermaid diagram generation.
        graph, diagram_collection = await asyncio.to_thread(
            _compute_architecture_cpu,
            contents,
            repo_desc.full_name,
            generate_diagrams,
        )

        # Phase 4: Persist nodes, edges, diagrams, and async diff cleanly.
        save_db = db if not isolated_mode else session_factory()
        try:
            snap_row = save_db.query(ArchitectureSnapshot).filter(ArchitectureSnapshot.id == snap_id).first()
            if snap_row is None:
                raise RuntimeError(f"ArchitectureSnapshot {snap_id} disappeared prior to persistence.")
            _persist_completed_snapshot(
                save_db,
                repo_desc.id,
                snap_row,
                graph,
                diagram_collection,
                commit_sha=commit_sha,
                commit_message=commit_message,
                file_hashes=file_hashes,
                collection_meta=collection_meta,
            )
            if previous_completed_id is not None and previous_completed_id != snap_row.id:
                await store_snapshot_diff_async(
                    db=save_db,
                    repository_id=repo_desc.id,
                    from_snapshot_id=previous_completed_id,
                    to_snapshot_id=snap_row.id,
                    git_renames=git_renames,
                )
                save_db.refresh(snap_row)
            if isolated_mode:
                save_db.expunge(snap_row)
            return snap_row
        finally:
            if isolated_mode:
                save_db.close()

    except ArchitectureAnalysisConflictError:
        raise
    except Exception as exc:
        err_db = db if not isolated_mode else session_factory()
        try:
            err_db.rollback()
            _mark_snapshot_failed(err_db, snap_id, str(exc))
            logger.exception("Architecture analysis failed for %s: %s", repo_desc.full_name, exc)
            prev_snap = _return_previous_completed(err_db)
            if prev_snap is not None:
                return prev_snap
            raise
        finally:
            if isolated_mode:
                err_db.close()
    finally:
        _IN_PROGRESS_REPOS.discard(repo_desc.id)


async def refresh_after_sync_if_enabled(
    db: Session | None,
    repository: Repository | int,
    github_token: str | None = None,
    *,
    bind: Any | None = None,
    repo_meta_override: dict[str, Any] | None = None,
) -> ArchitectureSnapshot | None:
    """Optional non-blocking hook called after repository sync."""
    if not settings.ARCHITECTURE_INTELLIGENCE_ENABLED:
        return None
    try:
        return await analyze_repository_architecture(
            db=db,
            repository=repository,
            force_refresh=False,
            generate_diagrams=True,
            github_token=github_token,
            bind=bind,
            repo_meta_override=repo_meta_override,
        )
    except Exception as exc:
        repo_label = str(repository) if isinstance(repository, int) else getattr(repository, "full_name", str(repository))
        logger.warning("Post-sync architecture refresh skipped for %s: %s", repo_label, exc)
        return None
