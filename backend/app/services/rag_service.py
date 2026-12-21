import asyncio
from collections import OrderedDict
from datetime import datetime, timezone
import hashlib
import json
import logging
import re
import time
from typing import Any, Sequence
from sqlalchemy import case, column, func, literal_column, or_, table, text
from sqlalchemy.orm import Session

from app.config import settings
from app.models.code_chunk import CodeChunk
from app.models.issue import Issue
from app.models.pull_request import PullRequest
from app.models.repository import Repository
from app.services.code_chunker import CodeChunker, DocumentChunkResult
from app.services.embedding_service import CONCEPT_MAP, EmbeddingService, HASH_PROVIDERS, split_code_identifiers
from app.services.llm_service import LLMResponse, LLMService, LLMServiceError

logger = logging.getLogger(__name__)
RAG_DOC_BATCH_SIZE = 250
RAG_ASYNC_EMBED_CONCURRENCY = 8
SQLITE_IN_CLAUSE_LIMIT = 500


def evidence_priority_key(item: dict[str, Any], idx: int = 0) -> tuple:
    """
    Deterministic relevance-aware ranking key for evidence selection and context budgeting.
    Prioritizes stack-trace matches, exact repository-relative path matches, relevance scores,
    and historical-commit reconstructions ahead of lower-signal semantic filler.
    """
    meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    rel = item.get("relevance_score")
    if rel is None:
        rel = item.get("score")
    score = float(rel) if rel is not None else 0.0
    stack_match = 1 if (meta.get("stack_trace_match") or item.get("stack_trace_match")) else 0
    exact_match = 1 if (meta.get("exact_path_match") or item.get("exact_path_match")) else 0
    hist_match = 1 if (meta.get("commit_sha") or item.get("commit_sha") or item.get("historical_baseline_aligned")) else 0
    return (-stack_match, -exact_match, -round(score, 6), -hist_match, idx)


def deduplicate_evidence_chunks(chunks: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """
    Relevance-aware, deterministic source deduplication for retrieved code chunks.
    Ranks candidate chunks by stack-trace/exact-path priority, relevance_score, and
    historical fidelity before deduplicating so stronger or late-appended evidence
    is never evicted by lower-scoring earlier results.
    """
    if not chunks or limit <= 0:
        return []

    ranked_candidates = [
        item for _, item in sorted(enumerate(chunks), key=lambda pair: evidence_priority_key(pair[1], pair[0]))
    ]

    deduped: list[dict[str, Any]] = []
    seen_spans: set[tuple[Any, str, int, int]] = set()
    seen_content_hashes: set[tuple[Any, str, str]] = set()

    for item in ranked_candidates:
        repo_id = item.get("repository_id")
        file_path = (item.get("file_path") or "").replace("\\", "/").strip().lstrip("/")
        start_line = item.get("start_line", 0)
        end_line = item.get("end_line", 0)
        content = item.get("content", "")

        # 1. Exact source span in the same file & repository
        span_key = (repo_id, file_path, start_line, end_line)
        if span_key in seen_spans:
            continue

        # 2. Exact content duplicate in the same file & repository
        content_hash = hashlib.sha256(content.strip().encode("utf-8")).hexdigest()
        content_key = (repo_id, file_path, content_hash)
        if content_key in seen_content_hashes:
            continue

        seen_spans.add(span_key)
        seen_content_hashes.add(content_key)
        deduped.append(item)
        if len(deduped) >= limit:
            break

    return deduped


FTS5_RESERVED_OPERATORS = {"AND", "OR", "NOT", "NEAR"}


def sanitize_fts5_term(term: str) -> str:
    """
    Strips FTS5 special query characters (*, ^, :, ", NEAR, NOT, AND, OR)
    and non-alphanumeric punctuation to prevent FTS5 syntax errors.
    """
    if not term:
        return ""
    upper_term = term.strip().upper()
    if upper_term in FTS5_RESERVED_OPERATORS:
        return ""
    cleaned = re.sub(r"[^\w]", "", term).strip()
    return cleaned


def build_fts5_match_query(query: str) -> tuple[str, list[str]]:
    """
    Constructs a safe, syntax-error-free FTS5 MATCH expression combining
    query terms and identifier expansion tokens with OR disjunction.
    Tokens are double-quoted to guarantee protection against FTS5 operator collisions.
    """
    terms = extract_query_terms(query)
    expanded = split_code_identifiers(query)
    expansion_terms = [
        t.lower() for t in expanded
        if not t.startswith("__") and len(t) >= 2
    ]
    all_tokens: list[str] = []
    seen: set[str] = set()
    for t in (terms + expansion_terms):
        clean = sanitize_fts5_term(t)
        if clean and len(clean) >= 2 and clean not in seen:
            seen.add(clean)
            all_tokens.append(clean)
    if not all_tokens:
        return "", []
    quoted_tokens = [f'"{tok}"' for tok in all_tokens[:24]]
    return " OR ".join(quoted_tokens), all_tokens


def is_fts5_available(db: Any, table_name: str = "code_chunks_fts") -> bool:
    """
    Checks if SQLite FTS5 is available, the virtual table exists, and is queryable.
    Returns False immediately if db is None, dialect is not SQLite, or table probe fails.
    """
    if db is None:
        return False
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table_name or ""):
        return False
    bind = getattr(db, "bind", None)
    if bind is None:
        getter = getattr(db, "get_bind", None)
        if callable(getter):
            try:
                bind = getter()
            except Exception:
                bind = None
    if bind is None:
        return False
    dialect_name = getattr(bind, "dialect", None)
    dialect_name = getattr(dialect_name, "name", "")
    if dialect_name != "sqlite":
        return False
    try:
        from app.database import is_engine_fts_ready

        if is_engine_fts_ready(bind) is False:
            return False
        res = db.execute(
            text("SELECT 1 FROM sqlite_master WHERE type='table' AND name=:table_name"),
            {"table_name": table_name},
        ).scalar()
        if not res:
            return False
        # Confirm the virtual table itself is readable (detects corrupt/incomplete vtable states)
        db.execute(text(f"SELECT rowid FROM {table_name} LIMIT 1")).fetchall()
        return True
    except Exception as e:
        logger.warning(f"FTS5 availability check failed for '{table_name}': {e}")
        return False


def extract_query_terms(query: str) -> list[str]:
    """Extracts significant tokens, identifiers, and concepts for database candidate filtering."""
    clean = re.sub(r"[^\w\s\.-]", " ", query.lower())
    raw_terms = [t.strip() for t in clean.split() if len(t.strip()) >= 3]
    terms: set[str] = set()
    stop_words = {"the", "and", "for", "with", "this", "that", "from", "how", "what", "where", "why", "when", "does"}
    for t in raw_terms:
        if t in stop_words:
            continue
        terms.add(t)
        if t in CONCEPT_MAP:
            terms.add(CONCEPT_MAP[t])
    return sorted(terms)[:12]


def fetch_candidate_chunks(
    chunk_query,
    query: str,
    max_candidates: int = 300,
    fts_table_name: str = "code_chunks_fts",
) -> list[Any]:
    """
    Selects candidate chunks across the eligible repository using SQLite FTS5 when available,
    with automatic fallback to SQL LIKE relevance scoring and stratified sampling.
    Preserves existing candidate ordering contracts and hybrid scoring compatibility.
    """
    clean_q = query.strip()
    if not clean_q:
        return []

    db = getattr(chunk_query, "session", None)
    candidates: list[Any] = []
    seen_ids: set[int] = set()
    retrieval_path = "none"

    # 1. SQLite FTS5 candidate selection (fast path)
    if db is not None and is_fts5_available(db, table_name=fts_table_name):
        match_expr, tokens = build_fts5_match_query(clean_q)
        if match_expr:
            try:
                fts_table = table(
                    fts_table_name,
                    column("rowid"),
                    column("file_path"),
                    column("content"),
                )
                fts_subq = (
                    db.query(
                        fts_table.c.rowid.label("fts_id"),
                        func.bm25(literal_column(fts_table_name)).label("rank"),
                    )
                    .select_from(fts_table)
                    .filter(literal_column(fts_table_name).op("MATCH")(match_expr))
                    .subquery()
                )
                fts_matches = (
                    chunk_query.join(fts_subq, CodeChunk.id == fts_subq.c.fts_id)
                    .order_by(fts_subq.c.rank.asc(), CodeChunk.id.asc())
                    .limit(max_candidates)
                    .all()
                )
                for cand in fts_matches:
                    chunk = cand[0] if hasattr(cand, "__getitem__") else cand
                    chunk_id = getattr(chunk, "id", None)
                    if chunk_id is not None and chunk_id not in seen_ids:
                        candidates.append(cand)
                        seen_ids.add(chunk_id)
                retrieval_path = "fts5"
            except Exception as e:
                logger.warning(
                    f"FTS5 candidate retrieval failed ({e.__class__.__name__}), falling back to LIKE scan."
                )
                retrieval_path = "fts5_error"

    # 2. Fallback to SQL LIKE retrieval if FTS was unavailable, failed, or produced < 10 candidates
    if len(candidates) < 10:
        base_terms = extract_query_terms(clean_q)
        expanded = split_code_identifiers(clean_q)
        expansion_terms = [
            t.lower() for t in expanded
            if not t.startswith("__") and len(t) >= 2
        ]
        seen_terms: set[str] = set()
        like_terms: list[str] = []
        for t in (base_terms + expansion_terms):
            clean = re.sub(r"[^\w]", "", t).strip().lower()
            if clean and len(clean) >= 2 and clean not in seen_terms:
                seen_terms.add(clean)
                like_terms.append(clean)

        if not like_terms:
            words = re.findall(r"\w+", clean_q.lower())
            like_terms = [w for w in words if len(w) >= 2]

        like_terms = like_terms[:16]

        if like_terms:
            conditions = []
            score_parts = []
            for term in like_terms:
                conditions.append(CodeChunk.file_path.ilike(f"%{term}%"))
                conditions.append(CodeChunk.content.ilike(f"%{term}%"))
                score_parts.append(
                    case((CodeChunk.file_path.ilike(f"%{term}%"), 3), else_=0)
                    + case((CodeChunk.content.ilike(f"%{term}%"), 1), else_=0)
                )

            score_expr = sum(score_parts) if score_parts else CodeChunk.id

            try:
                term_matches = (
                    chunk_query.filter(or_(*conditions))
                    .order_by(score_expr.desc(), CodeChunk.id.asc())
                    .limit(max_candidates)
                    .all()
                )
                for cand in term_matches:
                    chunk = cand[0] if hasattr(cand, "__getitem__") else cand
                    chunk_id = getattr(chunk, "id", None)
                    if chunk_id is not None and chunk_id not in seen_ids:
                        candidates.append(cand)
                        seen_ids.add(chunk_id)
                        if len(candidates) >= max_candidates:
                            break
                if retrieval_path == "fts5":
                    retrieval_path = "fts5_with_like_fallback"
                elif retrieval_path == "fts5_error":
                    retrieval_path = "like_fallback_on_error"
                else:
                    retrieval_path = "like"
            except Exception as e:
                logger.warning(f"LIKE candidate retrieval failed ({e.__class__.__name__}).")

    # 3. Stratified sampling if candidates are few (< min(100, max_candidates))
    if len(candidates) < min(100, max_candidates):
        remaining = max_candidates - len(candidates)
        try:
            id_rows = chunk_query.with_entities(CodeChunk.id).order_by(CodeChunk.id.asc()).all()
            all_eligible_ids = [r[0] if hasattr(r, "__getitem__") else r for r in id_rows]
        except Exception:
            supplementary = chunk_query.order_by(CodeChunk.id.asc()).limit(max_candidates).all()
            all_eligible_ids = [
                getattr(r[0] if hasattr(r, "__getitem__") else r, "id", None)
                for r in supplementary
            ]
            all_eligible_ids = [cid for cid in all_eligible_ids if cid is not None]

        unseen_ids = [cid for cid in all_eligible_ids if cid not in seen_ids]

        if unseen_ids:
            if len(unseen_ids) <= remaining:
                sample_ids = unseen_ids
            else:
                step = len(unseen_ids) / remaining
                sample_ids = [unseen_ids[int(i * step)] for i in range(remaining)]

            try:
                supplementary = (
                    chunk_query.filter(CodeChunk.id.in_(sample_ids))
                    .order_by(CodeChunk.id.asc())
                    .all()
                )
                for cand in supplementary:
                    chunk = cand[0] if hasattr(cand, "__getitem__") else cand
                    chunk_id = getattr(chunk, "id", None)
                    if chunk_id is not None and chunk_id not in seen_ids:
                        candidates.append(cand)
                        seen_ids.add(chunk_id)
            except Exception as e:
                logger.warning(f"Stratified candidate sampling failed ({e.__class__.__name__}).")

    logger.debug(
        f"fetch_candidate_chunks: path={retrieval_path}, total_candidates={len(candidates)}"
    )
    return candidates


_DUPLICATE_COMPARISON_CACHE: OrderedDict[tuple[Any, ...], tuple[float, list[dict[str, Any]]]] = OrderedDict()
_DUPLICATE_COMPARISON_CACHE_MAX = 512
_DUPLICATE_COMPARISON_CACHE_TTL_SECONDS = 3600.0


def _issue_digest(issue: Issue) -> str:
    payload = f"{issue.title or ''}\n{issue.body or ''}".encode("utf-8", errors="ignore")
    return hashlib.sha256(payload).hexdigest()


class RAGService:
    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        llm_service: LLMService | None = None,
        chunker: CodeChunker | None = None,
        retrieval_coordinator: Any | None = None,
    ):
        self.embedding_service = embedding_service or EmbeddingService()
        self.llm_service = llm_service or LLMService()
        self.chunker = chunker or CodeChunker(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )
        self._retrieval_coordinator = retrieval_coordinator

    def _get_retrieval_coordinator(self):
        if self._retrieval_coordinator is None:
            from app.services.vector_store.retrieval_service import VectorRetrievalCoordinator

            self._retrieval_coordinator = VectorRetrievalCoordinator()
        return self._retrieval_coordinator

    async def index_document(
        self,
        db: Session,
        repository_id: int,
        document_id: str,
        content: str,
        source_type: str = "documentation",
        source_url: str | None = None,
        file_path: str | None = None,
        language: str | None = None,
        extra_metadata: dict[str, Any] | None = None,
        repo_name: str | None = None,
        commit: bool = True,
        existing_chunks_map: dict[str, list[CodeChunk]] | None = None,
    ) -> int:
        """
        Splits and persists an individual document into the vector store.
        Skips re-embedding if chunks already exist with the same content hash.
        Removes stale chunks for this document.
        """
        if not content or not content.strip():
            return 0

        if repo_name is None:
            repo = db.query(Repository).filter(Repository.id == repository_id).first()
            repo_name = repo.full_name if repo else None

        chunks = self.chunker.chunk_document(
            document_id=str(document_id),
            content=content,
            source_type=source_type,
            source_url=source_url,
            repository_id=repository_id,
            repository_name=repo_name,
            file_path=file_path,
            language=language,
            extra_metadata=extra_metadata,
        )
        if not chunks:
            return 0

        # Check existing chunks for this document before starting any write operations
        if existing_chunks_map is not None:
            existing = existing_chunks_map.get(str(document_id), [])
        else:
            existing = (
                db.query(CodeChunk)
                .filter(
                    CodeChunk.repository_id == repository_id,
                    CodeChunk.document_id == str(document_id),
                    CodeChunk.source_type == source_type,
                )
                .all()
            )
        new_hashes = {c.chunk_hash for c in chunks}

        # Identify reusable vs stale/duplicate/incompatible chunks without opening a write txn across awaits
        reusable_hashes: dict[str, CodeChunk] = {}
        stale_chunks: list[CodeChunk] = []
        for old_chunk in existing:
            if (
                old_chunk.chunk_hash in new_hashes
                and old_chunk.chunk_hash not in reusable_hashes
                and self.embedding_service.is_compatible_chunk(old_chunk)
            ):
                reusable_hashes[old_chunk.chunk_hash] = old_chunk
            else:
                stale_chunks.append(old_chunk)

        chunks_to_embed = [chunk for chunk in chunks if chunk.chunk_hash not in reusable_hashes]
        computed_embeddings: list[tuple[DocumentChunkResult, list[float], dict[str, Any]]] = []
        for chunk in chunks_to_embed:
            emb = await self.embedding_service.get_embedding(chunk.content)
            emb_meta = self.embedding_service.resolve_embedding_metadata(emb)
            computed_embeddings.append((chunk, emb, emb_meta))

        for old_chunk in stale_chunks:
            db.delete(old_chunk)

        now_utc = datetime.now(timezone.utc)
        new_records: list[CodeChunk] = []
        for chunk, emb, emb_meta in computed_embeddings:
            chunk_meta = dict(chunk.metadata or {})
            chunk_meta["embedding_representation"] = emb_meta["representation"]
            chunk_meta["embedding_version"] = emb_meta["version"]

            new_records.append(
                CodeChunk(
                    repository_id=repository_id,
                    file_path=chunk.file_path,
                    language=chunk.language,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    chunk_hash=chunk.chunk_hash,
                    content=chunk.content,
                    embedding=emb,
                    source_type=source_type,
                    document_id=chunk.document_id,
                    source_url=chunk.source_url,
                    chunk_metadata=chunk_meta,
                    embedding_provider=emb_meta["provider"],
                    embedding_model=emb_meta["model"],
                    embedding_dim=len(emb),
                    embedding_version=emb_meta["version"],
                    indexed_at=now_utc,
                )
            )
        if new_records:
            db.add_all(new_records)

        if commit:
            db.commit()
        else:
            db.flush()
        return len(reusable_hashes) + len(new_records)

    def _prepare_rag_batch_cpu(
        self,
        *,
        repository_id: int,
        repo_name: str | None,
        doc_batch: list[tuple[str, str, str, str | None, str, str, dict[str, Any]]],
        existing_entries_by_doc: dict[tuple[str, str], list[tuple[int, str, bool]]],
        compute_local_embeddings: bool,
    ) -> tuple[
        int,
        list[int],
        list[tuple[DocumentChunkResult, list[float] | None, dict[str, Any] | None]],
    ]:
        """
        Pure CPU batch preparation (safe to run inside asyncio.to_thread without touching DB).
        Chunks all documents in the batch, identifies reusable vs stale chunks, and computes
        deterministic local hash embeddings when configured.
        """
        reused_count = 0
        delete_ids: list[int] = []
        prepared_chunks: list[tuple[DocumentChunkResult, list[float] | None, dict[str, Any] | None]] = []

        for doc_id, content, src_type, src_url, f_path, lang, extra in doc_batch:
            if not content or not content.strip():
                continue

            chunks = self.chunker.chunk_document(
                document_id=doc_id,
                content=content,
                source_type=src_type,
                source_url=src_url,
                repository_id=repository_id,
                repository_name=repo_name,
                file_path=f_path,
                language=lang,
                extra_metadata=extra,
            )
            existing_entries = existing_entries_by_doc.get((src_type, doc_id), [])
            if not chunks:
                delete_ids.extend(cid for cid, _, _ in existing_entries)
                continue

            new_hashes = {c.chunk_hash for c in chunks}
            reusable_hashes: set[str] = set()
            for cid, old_hash, is_compat in existing_entries:
                if is_compat and old_hash in new_hashes and old_hash not in reusable_hashes:
                    reusable_hashes.add(old_hash)
                else:
                    delete_ids.append(cid)

            for chunk in chunks:
                if chunk.chunk_hash in reusable_hashes:
                    reused_count += 1
                    continue
                if compute_local_embeddings:
                    emb, emb_meta = self.embedding_service.embed_local_with_metadata(chunk.content)
                    prepared_chunks.append((chunk, emb, emb_meta))
                else:
                    prepared_chunks.append((chunk, None, None))

        return reused_count, delete_ids, prepared_chunks

    async def index_repository_issues_and_prs(
        self,
        db: Session,
        repository: Repository,
    ) -> int:
        """
        Indexes all ingested issues and PRs for a repository into the vector store using
        worker-thread CPU chunking/embedding and batched SQL commits to keep the event loop responsive.
        """
        t_start = time.perf_counter()
        repo_id = repository.id
        repo_name = repository.full_name

        # Pre-fetch existing chunk metadata via narrow projection to avoid ORM identity-map bloat
        existing_rows = (
            db.query(
                CodeChunk.id,
                CodeChunk.document_id,
                CodeChunk.source_type,
                CodeChunk.chunk_hash,
                CodeChunk.embedding_provider,
                CodeChunk.embedding_model,
                CodeChunk.embedding_dim,
                CodeChunk.embedding_version,
                CodeChunk.embedding,
            )
            .filter(
                CodeChunk.repository_id == repo_id,
                CodeChunk.source_type.in_(["issue", "pull_request"]),
            )
            .all()
        )
        existing_map: dict[tuple[str, str], list[tuple[int, str, bool]]] = {}
        for cid, doc_id, src_type, chunk_hash, emb_prov, emb_model, emb_dim, emb_ver, emb_vec in existing_rows:
            is_compat = bool(
                isinstance(emb_vec, (list, tuple))
                and len(emb_vec) > 0
                and self.embedding_service.is_compatible_metadata(
                    stored_provider=emb_prov,
                    stored_model=emb_model,
                    stored_dim=emb_dim,
                    stored_version=emb_ver,
                    stored_vector=emb_vec,
                )
            )
            existing_map.setdefault((str(src_type), str(doc_id)), []).append((cid, chunk_hash, is_compat))

        issue_rows = (
            db.query(
                Issue.id,
                Issue.issue_number,
                Issue.title,
                Issue.body,
                Issue.state,
                Issue.labels,
                Issue.author,
                Issue.html_url,
            )
            .filter(Issue.repository_id == repo_id)
            .all()
        )
        pr_rows = (
            db.query(
                PullRequest.id,
                PullRequest.pr_number,
                PullRequest.title,
                PullRequest.body,
                PullRequest.state,
                PullRequest.author,
                PullRequest.html_url,
            )
            .filter(PullRequest.repository_id == repo_id)
            .all()
        )

        all_docs: list[tuple[str, str, str, str | None, str, str, dict[str, Any]]] = []
        seen_doc_keys: set[tuple[str, str]] = set()

        for issue_id, issue_number, title, body, state, labels, author, html_url in issue_rows:
            doc_id = f"issue_{issue_number}"
            key = ("issue", doc_id)
            if key in seen_doc_keys:
                continue
            seen_doc_keys.add(key)
            labels_str = ", ".join(
                lbl.get("name", "") if isinstance(lbl, dict) else str(lbl)
                for lbl in (labels or [])
            )
            doc_content = (
                f"Issue #{issue_number}: {title}\nState: {state}\n"
                f"Labels: {labels_str}\nAuthor: {author or 'unknown'}\n\n{body or ''}"
            )
            all_docs.append((
                doc_id,
                doc_content,
                "issue",
                html_url,
                f"issues/{issue_number}.md",
                "markdown",
                {
                    "issue_id": issue_id,
                    "issue_number": issue_number,
                    "title": title,
                    "author": author,
                    "state": state,
                },
            ))

        for pr_id, pr_number, title, body, state, author, html_url in pr_rows:
            doc_id = f"pr_{pr_number}"
            key = ("pull_request", doc_id)
            if key in seen_doc_keys:
                continue
            seen_doc_keys.add(key)
            doc_content = (
                f"Pull Request #{pr_number}: {title}\nState: {state}\n"
                f"Author: {author or 'unknown'}\n\n{body or ''}"
            )
            all_docs.append((
                doc_id,
                doc_content,
                "pull_request",
                html_url,
                f"pull_requests/{pr_number}.md",
                "markdown",
                {
                    "pr_id": pr_id,
                    "pr_number": pr_number,
                    "title": title,
                    "state": state,
                },
            ))

        if not all_docs:
            return 0

        uses_sync_hash_embeddings = (
            getattr(self.embedding_service, "provider", None) in HASH_PROVIDERS
            and getattr(getattr(self.embedding_service, "get_embedding", None), "__func__", None)
            is EmbeddingService.get_embedding
            and getattr(getattr(self.embedding_service, "get_embedding_with_metadata", None), "__func__", None)
            is EmbeddingService.get_embedding_with_metadata
            and getattr(getattr(self.embedding_service, "embed_local_with_metadata", None), "__func__", None)
            is EmbeddingService.embed_local_with_metadata
        )

        total_chunks = 0
        total_reused = 0
        total_inserted = 0
        total_deleted = 0
        commits_count = 0

        for start_idx in range(0, len(all_docs), RAG_DOC_BATCH_SIZE):
            doc_batch = all_docs[start_idx : start_idx + RAG_DOC_BATCH_SIZE]
            batch_existing = {
                (src_type, doc_id): existing_map.get((src_type, doc_id), [])
                for doc_id, _, src_type, *_ in doc_batch
            }

            reused_count, delete_ids, prepared_chunks = await asyncio.to_thread(
                self._prepare_rag_batch_cpu,
                repository_id=repo_id,
                repo_name=repo_name,
                doc_batch=doc_batch,
                existing_entries_by_doc=batch_existing,
                compute_local_embeddings=uses_sync_hash_embeddings,
            )

            if not uses_sync_hash_embeddings and prepared_chunks:
                sem = asyncio.Semaphore(RAG_ASYNC_EMBED_CONCURRENCY)

                async def _embed_async(item: tuple[DocumentChunkResult, list[float] | None, dict[str, Any] | None]):
                    chunk_obj = item[0]
                    async with sem:
                        emb = await self.embedding_service.get_embedding(chunk_obj.content)
                        emb_meta = self.embedding_service.resolve_embedding_metadata(emb)
                        return chunk_obj, emb, emb_meta

                prepared_chunks = list(
                    await asyncio.gather(*(_embed_async(it) for it in prepared_chunks))
                )

            if delete_ids or prepared_chunks:
                batch_now = datetime.now(timezone.utc)
                try:
                    for del_offset in range(0, len(delete_ids), SQLITE_IN_CLAUSE_LIMIT):
                        del_slice = delete_ids[del_offset : del_offset + SQLITE_IN_CLAUSE_LIMIT]
                        (
                            db.query(CodeChunk)
                            .filter(CodeChunk.id.in_(del_slice))
                            .delete(synchronize_session=False)
                        )

                    new_records: list[CodeChunk] = []
                    for chunk, emb, emb_meta in prepared_chunks:
                        assert emb is not None and emb_meta is not None
                        chunk_meta = dict(chunk.metadata or {})
                        chunk_meta["embedding_representation"] = emb_meta["representation"]
                        chunk_meta["embedding_version"] = emb_meta["version"]
                        new_records.append(
                            CodeChunk(
                                repository_id=repo_id,
                                file_path=chunk.file_path,
                                language=chunk.language,
                                start_line=chunk.start_line,
                                end_line=chunk.end_line,
                                chunk_hash=chunk.chunk_hash,
                                content=chunk.content,
                                embedding=emb,
                                source_type=chunk.source_type,
                                document_id=chunk.document_id,
                                source_url=chunk.source_url,
                                chunk_metadata=chunk_meta,
                                embedding_provider=emb_meta["provider"],
                                embedding_model=emb_meta["model"],
                                embedding_dim=len(emb),
                                embedding_version=emb_meta["version"],
                                indexed_at=batch_now,
                            )
                        )
                    if new_records:
                        db.add_all(new_records)
                    db.commit()
                    commits_count += 1
                    total_inserted += len(new_records)
                    total_deleted += len(delete_ids)
                except Exception:
                    db.rollback()
                    raise

            total_reused += reused_count
            total_chunks += reused_count + len(prepared_chunks)
            # Yield cleanly so background tasks (like code indexing) and API handlers stay responsive
            await asyncio.sleep(0)

        elapsed = time.perf_counter() - t_start
        logger.info(
            "RAG issue/PR indexing completed for %s: docs=%d chunks=%d inserted=%d reused=%d deleted=%d commits=%d duration=%.3fs",
            repo_name,
            len(all_docs),
            total_chunks,
            total_inserted,
            total_reused,
            total_deleted,
            commits_count,
            elapsed,
        )
        return total_chunks

    async def retrieve_evidence(
        self,
        db: Session,
        query: str,
        repository_id: int | None = None,
        user_id: int | None = None,
        top_k: int | None = None,
        threshold: float | None = None,
        source_types: list[str] | None = None,
        allowed_repository_ids: Sequence[int] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieves top relevant chunks with repository/user authorization filtering.
        Routes via Stage 2D VectorRetrievalCoordinator (`disabled` when QDRANT_ENABLED=false,
        `shadow` default when QDRANT_ENABLED=true, or isolated opt-in `vector_only`).
        """
        clean_q = query.strip()
        if not clean_q:
            return []

        if allowed_repository_ids is not None and len(allowed_repository_ids) == 0:
            return []

        limit = top_k or settings.RAG_TOP_K
        min_sim = threshold if threshold is not None else settings.RAG_SIMILARITY_THRESHOLD

        async def _run_sqlite_query(scoped_source_types: Sequence[str] | None) -> list[dict[str, Any]]:
            # 1. Compute query embedding
            query_emb = await self.embedding_service.get_embedding(clean_q)

            # 2. Query vector store with repository and user scoping
            chunk_query = db.query(CodeChunk, Repository.full_name).join(
                Repository, CodeChunk.repository_id == Repository.id
            )
            if user_id is not None:
                chunk_query = chunk_query.filter(Repository.user_id == user_id)
            if repository_id is not None:
                chunk_query = chunk_query.filter(CodeChunk.repository_id == repository_id)
            if allowed_repository_ids is not None:
                chunk_query = chunk_query.filter(CodeChunk.repository_id.in_(list(allowed_repository_ids)))
            if scoped_source_types:
                chunk_query = chunk_query.filter(CodeChunk.source_type.in_(scoped_source_types))

            # Intelligent candidate pre-filtering across the entire repository
            candidates = fetch_candidate_chunks(chunk_query, clean_q, max_candidates=300)
            if not candidates:
                return []

            scored_results: list[dict[str, Any]] = []
            for chunk, repo_name in candidates:
                score = self.embedding_service.hybrid_relevance_score(
                    query=clean_q,
                    query_embedding=query_emb,
                    content=chunk.content,
                    content_embedding=chunk.embedding,
                    file_path=chunk.file_path,
                )
                if score >= min_sim:
                    scored_results.append({
                        "id": chunk.id,
                        "repository_id": chunk.repository_id,
                        "repository_name": repo_name,
                        "file_path": chunk.file_path,
                        "source_type": chunk.source_type or "code",
                        "document_id": chunk.document_id,
                        "source_url": chunk.source_url,
                        "language": chunk.language or "text",
                        "start_line": chunk.start_line,
                        "end_line": chunk.end_line,
                        "content": chunk.content,
                        "relevance_score": score,
                        "metadata": chunk.chunk_metadata or {},
                    })

            scored_results.sort(key=lambda x: x["relevance_score"], reverse=True)
            return deduplicate_evidence_chunks(scored_results, limit)

        async def _sqlite_retrieve() -> list[dict[str, Any]]:
            return await _run_sqlite_query(source_types)

        needs_code_comparator = source_types is None or set(source_types) != {"code"}
        code_comparator = (lambda: _run_sqlite_query(["code"])) if needs_code_comparator else None

        coordinator = self._get_retrieval_coordinator()
        return await coordinator.execute_retrieval(
            db,
            query=clean_q,
            repository_id=repository_id,
            user_id=user_id,
            allowed_repository_ids=allowed_repository_ids,
            limit=limit,
            min_sim=min_sim,
            source_types=source_types,
            sqlite_executor=_sqlite_retrieve,
            sqlite_code_comparator=code_comparator,
        )

    async def diagnose_issue_rag(
        self,
        db: Session,
        issue: Issue,
        signals: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Executes an end-to-end RAG diagnosis for a GitHub issue using retrieved repository evidence
        and the configured LLM pipeline (Ollama -> Gemini fallback).
        """
        issue_text = f"{issue.title}\n\n{issue.body or ''}"
        labels_list = [
            lbl.get("name", "") if isinstance(lbl, dict) else str(lbl)
            for lbl in (issue.labels or [])
        ]

        # 1. Retrieve evidence chunks across code and documentation for this repo (full text, no 600-char truncation)
        evidence_chunks = await self.retrieve_evidence(
            db=db,
            query=issue_text.strip(),
            repository_id=issue.repository_id,
            top_k=settings.RAG_TOP_K,
        )

        # Format evidence context
        evidence_blocks = []
        for i, c in enumerate(evidence_chunks, 1):
            source_desc = f"{c['file_path']} (L{c['start_line']}-{c['end_line']})"
            if c.get("source_url"):
                source_desc += f" <{c['source_url']}>"
            evidence_blocks.append(f"[{i}] {source_desc}:\n```\n{c['content'][:1200]}\n```")

        context_str = "\n\n".join(evidence_blocks) if evidence_blocks else "No relevant repository source code or documentation evidence found in index."

        prompt = f"""You are RepoMind's AI Triage & Root Cause Intelligence Agent.
Analyze the following GitHub issue strictly using the provided repository evidence.

## Issue Details:
- Number: #{issue.issue_number}
- Title: {issue.title}
- Labels: {json.dumps(labels_list)}
- Author: {issue.author or 'Unknown'}
- Description:
{issue.body or 'No body provided.'}

## Retrieved Repository Evidence:
{context_str}

## Strict Instructions:
1. Base all conclusions strictly on verified evidence. Distinguish verified facts from hypotheses and unverified assumptions.
2. If evidence is insufficient or missing, state that explicitly. Do NOT invent nonexistent files, lines, or patches.
3. Classify category into one of: "bug", "feature_request", "improvement", "question", "documentation".
4. Estimate priority into one of: "P0_CRITICAL", "P1_HIGH", "P2_MEDIUM", "P3_LOW" based on demonstrated impact, severity, urgency, affected users, and supporting evidence. Preserve provisional priority when impact is unknown. Never present heuristic scores as probabilities.
5. Provide issue-type-aware analysis ("Issue Analysis & Evidence"):
   - For bugs: explain suspected root causes, failure mechanism, and code path.
   - For documentation: describe requested clarifications, missing sections, or outdated text.
   - For feature requests: describe requirements, architectural considerations, and acceptance criteria.
   - For questions: provide evidence-backed answers grounded in repository source code or docs.
6. Provide an AI-generated Proposed Solution:
   - Concrete, step-by-step implementation steps.
   - Target file(s) to modify (must be from verified repository evidence, or null if context missing).
   - Suggested code patch (in unified diff format) or documentation change snippet (null if context missing).
   - Automated verification or regression test code (null if context missing).
   - Clear explanation of the fix and explicitly identify missing context or unknowns.
   - Note: RepoMind is read-only and does not automatically modify GitHub issues or repositories.
7. Separate evidence explicitly into:
   - reporter_claims: claims asserted by the issue author.
   - verified_facts: facts corroborated by retrieved repository source chunks with citations.
   - hypotheses: AI deductions that require verification.
   - unknowns: missing details, unverified environments, or unindexed files.
8. Return ONLY a valid JSON object matching this schema:
{{
  "category": "bug" | "feature_request" | "improvement" | "question" | "documentation",
  "priority": "P0_CRITICAL" | "P1_HIGH" | "P2_MEDIUM" | "P3_LOW",
  "confidence": float (between 0.0 and 1.0),
  "root_cause_hypothesis": "Type-aware analysis and evidence explanation",
  "priority_rationale": "Evidence-based reason for priority; state provisional if impact is unknown",
  "affected_components": ["list of actual file paths from evidence"],
  "evidence_breakdown": {{
    "reporter_claims": ["claim 1", "claim 2"],
    "verified_facts": [{{"fact": "corroborated fact", "citation": "file_path:start-end"}}],
    "hypotheses": ["hypothesis 1"],
    "unknowns": ["missing detail 1"]
  }},
  "proposed_solution": {{
    "target_file": "path/to/file.ext or null if insufficient context",
    "implementation_steps": [
      "1. ...",
      "2. ..."
    ],
    "proposed_code_patch": "unified diff patch or markdown change or null if insufficient context",
    "verification_test_code": "regression or validation test snippet or null if insufficient context",
    "explanation": "Rationale for proposed fix, trade-offs, and missing context warnings"
  }},
  "recommendations": [
    {{
      "action_type": "investigate" | "verify" | "test" | "fix" | "document",
      "action_title": "Short title",
      "rationale": "Why this action is needed based on evidence",
      "severity": "critical" | "high" | "medium" | "low"
    }}
  ]
}}"""

        system_prompt = (
            "You are an expert software engineer and automated issue triage agent. "
            "You produce factual, evidence-grounded JSON analyses. Never hallucinate nonexistent code or files. "
            "Distinguish reporter claims from repository facts, hypotheses, and unknowns."
        )

        response = await self.llm_service.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=0.1,
        )

        parsed = response.parsed_json or {}
        proposed = parsed.get("proposed_solution")
        if not isinstance(proposed, dict):
            proposed = {}
        evidence_breakdown = parsed.get("evidence_breakdown")
        if not isinstance(evidence_breakdown, dict):
            evidence_breakdown = {}

        # Target file resolution: support target_file and fix_target_file at proposed or top-level
        target_file = (
            proposed.get("target_file")
            or proposed.get("fix_target_file")
            or parsed.get("target_file")
            or parsed.get("fix_target_file")
        )
        valid_evidence_paths = {c["file_path"] for c in evidence_chunks if c.get("file_path")}
        if target_file and valid_evidence_paths:
            matched_path = next(
                (p for p in valid_evidence_paths if p == target_file or p.endswith(target_file) or target_file.endswith(p)),
                None
            )
            target_file = matched_path
        elif target_file and not valid_evidence_paths:
            # If evidence chunks are not yet indexed, allow target_file if mentioned in issue text
            if target_file not in issue_text:
                target_file = None

        # Implementation steps resolution
        raw_steps = proposed.get("implementation_steps") or parsed.get("implementation_steps") or []
        if isinstance(raw_steps, str):
            implementation_steps = [s.strip() for s in raw_steps.splitlines() if s.strip()]
        elif isinstance(raw_steps, list):
            implementation_steps = [str(s).strip() for s in raw_steps if str(s).strip()]
        else:
            implementation_steps = []

        proposed_code_patch = (
            proposed.get("proposed_code_patch")
            or proposed.get("code_patch")
            or proposed.get("patch")
            or parsed.get("proposed_code_patch")
            or parsed.get("code_patch")
            or parsed.get("patch")
        )
        verification_test_code = (
            proposed.get("verification_test_code")
            or proposed.get("test_code")
            or proposed.get("test")
            or parsed.get("verification_test_code")
            or parsed.get("test_code")
        )
        patch_explanation = (
            proposed.get("explanation")
            or proposed.get("patch_explanation")
            or proposed.get("solution_summary")
            or proposed.get("rationale")
            or parsed.get("patch_explanation")
            or parsed.get("explanation")
            or parsed.get("solution_summary")
        )

        return {
            "category": parsed.get("category", "bug"),
            "priority": parsed.get("priority", "P2_MEDIUM"),
            "confidence": float(parsed.get("confidence", 0.85)),
            "root_cause_hypothesis": parsed.get(
                "root_cause_hypothesis",
                parsed.get("issue_analysis", f"Analysis grounded in retrieved evidence via {response.provider}/{response.model}.")
            ),
            "priority_rationale": parsed.get("priority_rationale", "Estimated based on impact and severity reported in issue."),
            "affected_components": [p for p in parsed.get("affected_components", []) if p in valid_evidence_paths] or [c["file_path"] for c in evidence_chunks[:4]],
            "recommendations": parsed.get("recommendations", []),
            "evidence": evidence_chunks,
            "provider": response.provider,
            "model": response.model,
            "provider_failover": response.provider_failover,
            "fallback_used": response.fallback_used,
            "fix_target_file": target_file,
            "implementation_steps": implementation_steps,
            "proposed_code_patch": proposed_code_patch,
            "verification_test_code": verification_test_code,
            "patch_explanation": patch_explanation,
            "reporter_claims": evidence_breakdown.get("reporter_claims") or [],
            "verified_facts": evidence_breakdown.get("verified_facts") or [],
            "hypotheses": evidence_breakdown.get("hypotheses") or [],
            "unknowns": evidence_breakdown.get("unknowns") or [],
        }

    async def compare_duplicates(
        self,
        db: Session,
        issue: Issue,
        candidate_issues: list[Issue],
    ) -> list[dict[str, Any]]:
        """
        Uses semantic similarity candidates and prompts the LLM to verify whether candidates are genuine duplicates.
        Caches only complete, valid LLM comparisons for unchanged issue content.
        """
        if not candidate_issues:
            return []

        provider_key = str(getattr(self.llm_service, "primary_provider", "") or "").lower()
        model_key = str(
            getattr(self.llm_service, "gemini_model", "")
            or getattr(self.llm_service, "ollama_model", "")
            or ""
        )
        cache_key = (
            issue.repository_id,
            issue.id,
            _issue_digest(issue),
            tuple((cand.id, _issue_digest(cand)) for cand in candidate_issues),
            provider_key,
            model_key,
        )
        now_ts = time.monotonic()
        cached_entry = _DUPLICATE_COMPARISON_CACHE.get(cache_key)
        if cached_entry is not None:
            cached_at, cached_items = cached_entry
            if (now_ts - cached_at) <= _DUPLICATE_COMPARISON_CACHE_TTL_SECONDS:
                _DUPLICATE_COMPARISON_CACHE.move_to_end(cache_key)
                return [dict(item) for item in cached_items]
            _DUPLICATE_COMPARISON_CACHE.pop(cache_key, None)

        candidates_text = []
        for cand in candidate_issues:
            candidates_text.append(
                f"- Candidate #{cand.issue_number}: \"{cand.title}\"\n  Body: {(cand.body or '')[:300]}"
            )

        prompt = f"""Compare the following target issue with potential duplicate candidates from the repository.

Target Issue #{issue.issue_number}:
Title: {issue.title}
Body: {(issue.body or '')[:600]}

Candidate Issues:
{chr(10).join(candidates_text)}

Determine which candidates (if any) are genuine duplicate issues versus merely related or distinct.
Return ONLY a valid JSON object matching this schema:
{{
  "comparisons": [
    {{
      "candidate_issue_number": int,
      "is_duplicate": bool,
      "explanation": "Detailed evidence-based explanation of similarity or difference",
      "similarity_confidence": float (0.0 to 1.0)
    }}
  ]
}}"""

        try:
            resp = await self.llm_service.generate(prompt=prompt)
            parsed = resp.parsed_json
            raw_items: list[Any] | None = None
            if isinstance(parsed, dict):
                candidate_list = (
                    parsed.get("comparisons")
                    or parsed.get("candidates")
                    or parsed.get("results")
                )
                if isinstance(candidate_list, list):
                    raw_items = candidate_list
            elif isinstance(parsed, list):
                raw_items = parsed

            if raw_items is None and getattr(resp, "content", None):
                content_str = str(resp.content).strip()
                arr_match = re.search(r"\[[\s\S]*\]", content_str)
                if arr_match:
                    try:
                        decoded = json.loads(arr_match.group(0))
                        if isinstance(decoded, list):
                            raw_items = decoded
                    except Exception:
                        raw_items = None

            if not raw_items:
                return []

            expected_numbers = {cand.issue_number for cand in candidate_issues}
            valid_entries: list[dict[str, Any]] = []
            seen_numbers: set[int] = set()
            for item in raw_items:
                if not isinstance(item, dict):
                    continue
                cand_num = item.get("candidate_issue_number")
                is_dup = item.get("is_duplicate")
                explanation = item.get("explanation")
                if (
                    isinstance(cand_num, int)
                    and not isinstance(cand_num, bool)
                    and cand_num in expected_numbers
                    and isinstance(is_dup, bool)
                    and isinstance(explanation, str)
                    and explanation.strip()
                ):
                    seen_numbers.add(cand_num)
                    valid_entries.append(dict(item))

            # Never cache incomplete responses missing any candidate or required fields
            if seen_numbers == expected_numbers and len(valid_entries) >= len(expected_numbers):
                _DUPLICATE_COMPARISON_CACHE[cache_key] = (
                    now_ts,
                    [dict(item) for item in valid_entries],
                )
                _DUPLICATE_COMPARISON_CACHE.move_to_end(cache_key)
                while len(_DUPLICATE_COMPARISON_CACHE) > _DUPLICATE_COMPARISON_CACHE_MAX:
                    _DUPLICATE_COMPARISON_CACHE.popitem(last=False)

            return valid_entries
        except Exception as e:
            logger.warning(f"Duplicate comparison LLM call failed: {e}")

        return []
