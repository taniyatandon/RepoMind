from datetime import datetime, timezone
import logging
import re
import time
from typing import Any
import uuid
from fastapi import HTTPException, status
from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from app.agents.issue_solver.patch_validator import validate_unified_diff
from app.authorization import get_owned_repository
from app.models.code_chunk import CodeChunk
from app.models.conversation import ChatMessage, Conversation
from app.models.repository import Repository
from app.schemas.conversation import (
    ChatMessageResponse,
    ConversationDetailResponse,
    ConversationSummaryResponse,
)
from app.services.chatbot_rag_service import (
    ChatTelemetryEvent,
    EvidenceValidationResult,
    analyze_chat_query,
    build_general_ai_prompts,
    build_grounded_prompts,
    build_hybrid_prompts,
    extract_called_or_imported_symbols,
    format_insufficient_evidence_response,
    format_no_repository_response,
    format_retrieval_only_fallback,
    get_chat_telemetry,
    route_chat_query,
    score_candidate_multi_signal,
    validate_citations,
    validate_retrieved_evidence,
    verify_answer_citations,
)
from app.services.llm_service import LLMService
from app.services.rag_service import RAGService

logger = logging.getLogger(__name__)

# Bounded context window configuration
MAX_HISTORY_MESSAGES = 6  # Last 3 user + 3 assistant turns
MAX_HISTORY_MSG_LENGTH = 1000  # Prevent individual past messages from bloating prompt

SOLUTION_INTENT_PATTERN = re.compile(
    r"\b(solution|patch|fix|diff|code change|source-code change|smallest change|how to fix|modify|resolve|implement)\b",
    re.IGNORECASE,
)

TEST_INTENT_PATTERN = re.compile(
    r"\b(test|tests|regression|verify|verification|assert)\b",
    re.IGNORECASE,
)

ARCHITECTURE_INTENT_PATTERN = re.compile(
    r"\b(architecture|overview|purpose|how does it work|how it works|component|components|structure|entry point|execution flow|lifecycle|module|modules|responsibility|responsibilities|data flow)\b",
    re.IGNORECASE,
)


def is_solution_requested(text: str) -> bool:
    """Detects whether user prompt requests a code solution, patch, or modification."""
    return bool(SOLUTION_INTENT_PATTERN.search(text))


def is_test_requested(text: str) -> bool:
    """Detects whether user prompt asks about regression tests or test cases."""
    return bool(TEST_INTENT_PATTERN.search(text))


def is_architecture_requested(text: str) -> bool:
    """Detects whether user prompt asks about repository architecture, purpose, or execution flow."""
    return bool(ARCHITECTURE_INTENT_PATTERN.search(text))


def extract_code_symbols_and_files(text: str) -> tuple[list[str], list[str]]:
    """Extracts candidate file paths and python code symbols from text."""
    files = [
        m for m in re.findall(r"(?:[\w.-]+[/\\])*[\w.-]+\.(?:py|js|ts|tsx|jsx|json|yaml|yml|md)", text)
        if not m.startswith("...")
    ]
    identifiers = re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]{3,}\b", text)
    stop_words = {
        "where", "which", "what", "when", "does", "fastapi", "trace", "exact", "files", "lines",
        "registered", "applications", "raising", "dispatch", "processing", "caught",
        "dispatched", "behavior", "values", "structures", "path", "serialization", "failure",
        "error", "raised", "return", "http", "instead", "request", "body", "contains",
        "fails", "query", "parameter", "accept", "without", "returning", "whereas",
        "model", "validation", "enforcing", "affect", "errors", "proposed", "solution",
        "smallest", "correct", "change", "provide", "evidence", "grounded", "unified", "diff",
        "patch", "regression", "tests", "verify", "should", "added", "during", "handle", "with",
        "this", "that", "these", "those", "have", "from", "into", "could", "would", "about"
    }
    symbols = [i for i in identifiers if i.lower() not in stop_words and not i.isdigit()]
    return list(dict.fromkeys(files)), list(dict.fromkeys(symbols))


def extract_patch_from_text(text: str) -> str | None:
    """Extracts unified diff block(s) from markdown text if present."""
    fence_matches = list(re.finditer(
        r"```(?:diff|patch)?\s*\n(--- (?:a/)?\S+[^\n]*\n\+\+\+ (?:b/)?\S+[^\n]*[\s\S]*?)```",
        text,
    ))
    if fence_matches:
        return "\n\n".join(m.group(1).strip() for m in fence_matches)
    raw_match = re.search(
        r"(--- (?:a/)?\S+[^\n]*\n\+\+\+ (?:b/)?\S+[^\n]*\s*\n@@[\s\S]+)",
        text,
    )
    if raw_match:
        return raw_match.group(1).strip()
    return None


class ConversationService:
    def __init__(
        self,
        rag_service: RAGService | None = None,
        llm_service: LLMService | None = None,
    ):
        self.rag_service = rag_service or RAGService()
        self.llm_service = llm_service or LLMService()

    def create_conversation(
        self,
        db: Session,
        user_id: int,
        title: str | None = None,
        repository_id: int | None = None,
    ) -> Conversation:
        """Creates a new persistent conversation for the authenticated user."""
        repo_name = None
        if repository_id is not None:
            # Validates ownership: prevents attaching conversations to unauthorized repositories
            repo = get_owned_repository(db, repo_id=repository_id, user_id=user_id)
            repo_name = repo.full_name

        conv_title = title.strip() if title and title.strip() else (
            f"Chat on {repo_name}" if repo_name else "New Conversation"
        )

        conversation = Conversation(
            user_id=user_id,
            repository_id=repository_id,
            title=conv_title[:255],
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc),
        )
        db.add(conversation)
        db.commit()
        db.refresh(conversation)
        return conversation

    def list_conversations(
        self,
        db: Session,
        user_id: int,
        repository_id: int | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[ConversationSummaryResponse], int]:
        """Lists conversations belonging strictly to the authenticated user."""
        query = db.query(Conversation, Repository.full_name).outerjoin(
            Repository, Conversation.repository_id == Repository.id
        ).filter(Conversation.user_id == user_id)

        if repository_id is not None:
            query = query.filter(Conversation.repository_id == repository_id)

        total = query.count()
        rows = (
            query.order_by(Conversation.updated_at.desc(), Conversation.id.desc())
            .offset(offset)
            .limit(limit)
            .all()
        )

        if not rows:
            return [], total

        conv_ids = [conv.id for conv, _ in rows]

        # Batch 1: Single query for message counts grouped by conversation_id
        counts_query = (
            db.query(ChatMessage.conversation_id, func.count(ChatMessage.id))
            .filter(ChatMessage.conversation_id.in_(conv_ids))
            .group_by(ChatMessage.conversation_id)
            .all()
        )
        counts_map = dict(counts_query)

        # Batch 2: Single query using window function (ROW_NUMBER() OVER PARTITION BY)
        # to fetch the latest message preview for each conversation in the page
        subq = (
            db.query(
                ChatMessage.conversation_id,
                ChatMessage.content,
                func.row_number()
                .over(
                    partition_by=ChatMessage.conversation_id,
                    order_by=(ChatMessage.created_at.desc(), ChatMessage.id.desc()),
                )
                .label("rn"),
            )
            .filter(ChatMessage.conversation_id.in_(conv_ids))
            .subquery()
        )
        last_msgs_rows = (
            db.query(subq.c.conversation_id, subq.c.content)
            .filter(subq.c.rn == 1)
            .all()
        )
        last_msgs_map = dict(last_msgs_rows)

        summaries: list[ConversationSummaryResponse] = []
        for conv, repo_full_name in rows:
            msg_count = counts_map.get(conv.id, 0)
            content = last_msgs_map.get(conv.id)
            preview = (content[:120] + "...") if content and len(content) > 120 else content

            summaries.append(
                ConversationSummaryResponse(
                    id=conv.id,
                    user_id=conv.user_id,
                    repository_id=conv.repository_id,
                    repository_name=repo_full_name,
                    title=conv.title,
                    created_at=conv.created_at,
                    updated_at=conv.updated_at,
                    message_count=msg_count,
                    last_message_preview=preview,
                )
            )

        return summaries, total

    def get_conversation_detail(
        self,
        db: Session,
        conversation_id: int,
        user_id: int,
    ) -> ConversationDetailResponse:
        """Retrieves an existing conversation with all messages, ensuring strict user isolation."""
        conv_row = (
            db.query(Conversation, Repository.full_name)
            .outerjoin(Repository, Conversation.repository_id == Repository.id)
            .filter(Conversation.id == conversation_id, Conversation.user_id == user_id)
            .first()
        )
        if not conv_row:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Conversation with ID {conversation_id} not found",
            )

        conv, repo_full_name = conv_row
        messages = (
            db.query(ChatMessage)
            .filter(ChatMessage.conversation_id == conv.id)
            .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
            .all()
        )

        return ConversationDetailResponse(
            id=conv.id,
            user_id=conv.user_id,
            repository_id=conv.repository_id,
            repository_name=repo_full_name,
            title=conv.title,
            created_at=conv.created_at,
            updated_at=conv.updated_at,
            messages=[ChatMessageResponse.model_validate(m) for m in messages],
        )

    def rename_conversation(
        self,
        db: Session,
        conversation_id: int,
        user_id: int,
        new_title: str,
    ) -> Conversation:
        """Renames a conversation ensuring strict user ownership."""
        conv = (
            db.query(Conversation)
            .filter(Conversation.id == conversation_id, Conversation.user_id == user_id)
            .first()
        )
        if not conv:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Conversation with ID {conversation_id} not found",
            )

        clean_title = new_title.strip()
        if not clean_title:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Conversation title cannot be empty",
            )

        conv.title = clean_title[:255]
        conv.updated_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(conv)
        return conv

    def delete_conversation(
        self,
        db: Session,
        conversation_id: int,
        user_id: int,
    ) -> bool:
        """Safely deletes a conversation and cascades to its messages."""
        conv = (
            db.query(Conversation)
            .filter(Conversation.id == conversation_id, Conversation.user_id == user_id)
            .first()
        )
        if not conv:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Conversation with ID {conversation_id} not found",
            )

        db.delete(conv)
        db.commit()
        return True

    async def send_message(
        self,
        db: Session,
        conversation_id: int,
        user_id: int,
        user_content: str,
    ) -> tuple[ChatMessage, ChatMessage]:
        """
        Appends user message, retrieves fresh repository evidence via multi-pass retrieval,
        generates grounded response using bounded dialogue context, runs AST patch validation
        if a patch was proposed, and persists the assistant reply.
        """
        conv_row = (
            db.query(Conversation, Repository.full_name)
            .outerjoin(Repository, Conversation.repository_id == Repository.id)
            .filter(Conversation.id == conversation_id, Conversation.user_id == user_id)
            .first()
        )
        if not conv_row:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Conversation with ID {conversation_id} not found",
            )

        conv, repo_full_name = conv_row
        clean_text = user_content.strip()
        if not clean_text:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Message content cannot be empty",
            )

        # 1. Persist user message (with retry deduplication)
        last_turn_msg = (
            db.query(ChatMessage)
            .filter(ChatMessage.conversation_id == conv.id)
            .order_by(ChatMessage.created_at.desc(), ChatMessage.id.desc())
            .first()
        )
        if last_turn_msg and last_turn_msg.role == "user" and last_turn_msg.content.strip() == clean_text:
            user_msg = last_turn_msg
            logger.info(f"Reusing unreplied user message {user_msg.id} for retry in conversation {conv.id}")
        else:
            user_msg = ChatMessage(
                conversation_id=conv.id,
                role="user",
                content=clean_text,
                created_at=datetime.now(timezone.utc),
            )
            db.add(user_msg)

            # Auto-update default title on first message
            if conv.title in ("New Conversation", f"Chat on {repo_full_name}"):
                auto_title = clean_text[:40] + ("..." if len(clean_text) > 40 else "")
                conv.title = auto_title

            conv.updated_at = datetime.now(timezone.utc)
            db.commit()
            db.refresh(user_msg)

        # Resolve allowed repository scope strictly owned by the authenticated user.
        owned_repos: list[Repository] = []
        if conv.repository_id is not None:
            owned_repo = get_owned_repository(db, repo_id=conv.repository_id, user_id=user_id)
            target_repo_ids = [conv.repository_id]
            repo_name_by_id: dict[int, str] = {conv.repository_id: repo_full_name or owned_repo.full_name}
            is_multi_repo = False
            scope_label: str | None = repo_name_by_id[conv.repository_id]
            has_indexed_repos = (
                db.query(CodeChunk.id)
                .filter(
                    CodeChunk.repository_id == conv.repository_id,
                    CodeChunk.source_type == "code",
                )
                .limit(1)
                .first()
                is not None
            )
        else:
            owned_repos = (
                db.query(Repository)
                .filter(Repository.user_id == user_id)
                .order_by(Repository.id.asc())
                .all()
            )
            owned_repo_ids = [r.id for r in owned_repos]
            indexed_repo_ids = (
                [
                    int(rid)
                    for (rid,) in (
                        db.query(CodeChunk.repository_id)
                        .filter(
                            CodeChunk.repository_id.in_(owned_repo_ids),
                            CodeChunk.source_type == "code",
                        )
                        .distinct()
                        .all()
                    )
                ]
                if owned_repo_ids
                else []
            )
            indexed_set = set(indexed_repo_ids)
            repo_name_by_id = {r.id: r.full_name for r in owned_repos if r.id in indexed_set}
            target_repo_ids = list(repo_name_by_id.keys())
            is_multi_repo = True
            has_indexed_repos = bool(target_repo_ids)
            repo_names = list(repo_name_by_id.values())
            scope_label = (
                ", ".join(repo_names[:5]) + (f", and {len(repo_names) - 5} more" if len(repo_names) > 5 else "")
                if repo_names
                else None
            )

        # 2. Retrieve bounded previous conversation context (last MAX_HISTORY_MESSAGES before user_msg)
        prior_messages = (
            db.query(ChatMessage)
            .filter(
                ChatMessage.conversation_id == conv.id,
                ChatMessage.id != user_msg.id,
            )
            .order_by(ChatMessage.created_at.desc(), ChatMessage.id.desc())
            .limit(MAX_HISTORY_MESSAGES)
            .all()
        )
        prior_messages.reverse()

        # 3. Intent-Aware Query Understanding & Intelligent Hybrid Routing
        req_t0 = time.perf_counter()
        solution_mode = is_solution_requested(clean_text)
        analysis = analyze_chat_query(
            clean_text,
            prior_messages,
            is_solution=solution_mode,
            is_test=is_test_requested(clean_text),
            is_architecture=is_architecture_requested(clean_text),
        )
        all_owned_names = list(repo_name_by_id.values()) or [r.full_name for r in owned_repos]
        route_decision = route_chat_query(
            clean_text,
            analysis,
            prior_messages,
            has_selected_repo=(conv.repository_id is not None),
            has_indexed_repos=has_indexed_repos,
            owned_repo_names=all_owned_names,
        )

        def _chunk_to_candidate(
            chunk_obj: CodeChunk,
            channel: str,
            *,
            raw_score: float = 0.0,
            relationship_match: bool = False,
        ) -> dict[str, Any]:
            return {
                "id": chunk_obj.id,
                "repository_id": chunk_obj.repository_id,
                "file_path": chunk_obj.file_path,
                "start_line": chunk_obj.start_line,
                "end_line": chunk_obj.end_line,
                "language": chunk_obj.language,
                "repository_name": repo_name_by_id.get(chunk_obj.repository_id, repo_full_name),
                "relevance_score": raw_score,
                "content": chunk_obj.content,
                "embedding": chunk_obj.embedding,
                "channel": channel,
                "relationship_match": relationship_match,
            }

        citations: list[dict[str, Any]] = []
        evidence_blocks: list[str] = []
        evidence_sufficient = False
        collected_by_key: dict[tuple[int | None, str, int, int], dict[str, Any]] = {}
        channels_used: list[str] = []
        candidate_counts: dict[str, int] = {}
        query_embedding: list[float] | None = None
        retrieval_failed = False

        def _add_cand(item: dict[str, Any]) -> None:
            cand_repo_id = item.get("repository_id")
            fpath = (item.get("file_path") or "").replace("\\", "/").strip()
            sline = int(item.get("start_line") or 0)
            eline = int(item.get("end_line") or sline)
            key = (cand_repo_id, fpath, sline, eline)
            existing = collected_by_key.get(key)
            if existing is None:
                collected_by_key[key] = item
            else:
                if item.get("embedding") and not existing.get("embedding"):
                    existing["embedding"] = item["embedding"]
                if item.get("relationship_match"):
                    existing["relationship_match"] = True
                if float(item.get("relevance_score") or 0.0) > float(existing.get("relevance_score") or 0.0):
                    existing["relevance_score"] = item["relevance_score"]

        reranked_candidates: list[dict[str, Any]] = []
        should_retrieve = route_decision.route in ("repo_grounded", "hybrid") and bool(target_repo_ids) and has_indexed_repos

        if should_retrieve:
            try:
                # Priority 1: Direct file matches for files mentioned in query or contextual follow-up
                if analysis.explicit_files:
                    channels_used.append("explicit_file")
                    p1_count = 0
                    for f in analysis.explicit_files[:4]:
                        f_matches = (
                            db.query(CodeChunk)
                            .filter(
                                CodeChunk.repository_id.in_(target_repo_ids),
                                CodeChunk.source_type == "code",
                                CodeChunk.file_path.ilike(f"%{f}"),
                            )
                            .order_by(CodeChunk.start_line.asc())
                            .limit(4)
                            .all()
                        )
                        for fm in f_matches:
                            _add_cand(_chunk_to_candidate(fm, "explicit_file", raw_score=0.99))
                            p1_count += 1
                    candidate_counts["explicit_file"] = p1_count

                # Priority 2: Direct definitions ONLY for genuine code-identifier symbols (word-boundary verified)
                if analysis.explicit_symbols:
                    channels_used.append("explicit_symbol")
                    p2_count = 0
                    for sym in analysis.explicit_symbols[:6]:
                        definition_filters = [
                            CodeChunk.content.ilike(f"%def {sym}%"),
                            CodeChunk.content.ilike(f"%class {sym}%"),
                            CodeChunk.content.ilike(f"%func {sym}%"),
                            CodeChunk.content.ilike(f"%fn {sym}%"),
                            CodeChunk.content.ilike(f"%function {sym}%"),
                            CodeChunk.content.ilike(f"%const {sym}%"),
                            CodeChunk.content.ilike(f"%interface {sym}%"),
                            CodeChunk.content.ilike(f"%type {sym}%"),
                        ]
                        sym_matches = (
                            db.query(CodeChunk)
                            .filter(
                                CodeChunk.repository_id.in_(target_repo_ids),
                                CodeChunk.source_type == "code",
                                or_(*definition_filters),
                            )
                            .limit(6)
                            .all()
                        )
                        sym_re = re.compile(rf"\b{re.escape(sym)}\b")
                        for sm in sym_matches:
                            if sym_re.search(sm.content or ""):
                                _add_cand(_chunk_to_candidate(sm, "explicit_symbol", raw_score=0.98))
                                p2_count += 1
                    candidate_counts["explicit_symbol"] = p2_count

                # Priority 3: Architecture & execution flow entry points
                if analysis.is_architecture:
                    channels_used.append("architecture_entrypoints")
                    entry_matches = (
                        db.query(CodeChunk)
                        .filter(
                            CodeChunk.repository_id.in_(target_repo_ids),
                            CodeChunk.source_type == "code",
                            or_(
                                CodeChunk.file_path.ilike("%main.py"),
                                CodeChunk.file_path.ilike("%app.py"),
                                CodeChunk.file_path.ilike("%__init__.py"),
                                CodeChunk.file_path.ilike("%index.ts"),
                                CodeChunk.file_path.ilike("%index.js"),
                                CodeChunk.file_path.ilike("%main.go"),
                                CodeChunk.file_path.ilike("%main.rs"),
                                CodeChunk.file_path.ilike("%core.py"),
                                CodeChunk.file_path.ilike("%server.py"),
                                CodeChunk.file_path.ilike("%server.ts"),
                                CodeChunk.file_path.ilike("%router.py"),
                                CodeChunk.file_path.ilike("%routes.py"),
                                CodeChunk.file_path.ilike("%routes.ts"),
                            ),
                        )
                        .order_by(CodeChunk.start_line.asc())
                        .limit(6)
                        .all()
                    )
                    for em in entry_matches:
                        _add_cand(_chunk_to_candidate(em, "architecture_entrypoints", raw_score=0.80))
                    candidate_counts["architecture_entrypoints"] = len(entry_matches)

                # Priority 4: Explicit test-file lookup only when user asks about tests
                if analysis.is_test:
                    channels_used.append("test_files")
                    test_matches = (
                        db.query(CodeChunk)
                        .filter(
                            CodeChunk.repository_id.in_(target_repo_ids),
                            CodeChunk.source_type == "code",
                            CodeChunk.file_path.ilike("%test%"),
                        )
                        .limit(4)
                        .all()
                    )
                    for tm in test_matches:
                        _add_cand(_chunk_to_candidate(tm, "test_files", raw_score=0.75))
                    candidate_counts["test_files"] = len(test_matches)

                # Priority 5: Semantic / Hybrid RAG retrieval (SQLite FTS5/128D or Qdrant via VectorRetrievalCoordinator)
                channels_used.append("rag_hybrid")
                rag_query = analysis.processed_query if len(analysis.processed_query.split()) >= 2 else clean_text
                rag_kwargs: dict[str, Any] = {
                    "db": db,
                    "repository_id": conv.repository_id,
                    "user_id": user_id,
                    "source_types": ["code"],
                }
                if is_multi_repo:
                    rag_kwargs["allowed_repository_ids"] = target_repo_ids
                rag_chunks = await self.rag_service.retrieve_evidence(
                    query=rag_query,
                    top_k=12,
                    threshold=0.08,
                    **rag_kwargs,
                )
                if analysis.expanded_query != rag_query and len(rag_chunks) < 6:
                    expanded_hits = await self.rag_service.retrieve_evidence(
                        query=analysis.expanded_query,
                        top_k=8,
                        threshold=0.10,
                        **rag_kwargs,
                    )
                    rag_chunks = list(rag_chunks or []) + list(expanded_hits or [])

                candidate_counts["rag_hybrid"] = len(rag_chunks or [])
                if rag_chunks:
                    chunk_ids = [c.get("id") for c in rag_chunks if c.get("id") is not None]
                    emb_by_id: dict[int, Any] = {}
                    if chunk_ids:
                        for cid, emb_val in (
                            db.query(CodeChunk.id, CodeChunk.embedding)
                            .filter(CodeChunk.id.in_(chunk_ids))
                            .all()
                        ):
                            emb_by_id[int(cid)] = emb_val
                    for rc in rag_chunks:
                        cid = rc.get("id")
                        rc_copy = dict(rc)
                        if cid is not None and int(cid) in emb_by_id:
                            rc_copy["embedding"] = emb_by_id[int(cid)]
                        if not rc_copy.get("repository_name"):
                            rc_repo_id = rc_copy.get("repository_id")
                            if rc_repo_id in repo_name_by_id:
                                rc_copy["repository_name"] = repo_name_by_id[rc_repo_id]
                        rc_copy.setdefault("channel", "rag_hybrid")
                        rc_copy["raw_vector_sim"] = float(rc.get("relevance_score") or 0.0)
                        _add_cand(rc_copy)

                # Priority 6: Concept-specific lexical probe for strong implementation terms
                if analysis.concept_strong_terms:
                    # Prioritize query-matched & expansion terms first so key concepts like 'jwt' are never truncated alphabetically
                    prioritized_terms: list[str] = [
                        t for t in (analysis.lexical_terms + analysis.expansion_terms)
                        if t in analysis.concept_strong_terms
                    ]
                    for t in sorted(analysis.concept_strong_terms):
                        if t not in prioritized_terms:
                            prioritized_terms.append(t)
                    strong_probe_terms = prioritized_terms[:12]
                    concept_filters = [CodeChunk.content.ilike(f"%{term}%") for term in strong_probe_terms]
                    concept_matches = (
                        db.query(CodeChunk)
                        .filter(
                            CodeChunk.repository_id.in_(target_repo_ids),
                            CodeChunk.source_type == "code",
                            or_(*concept_filters),
                        )
                        .limit(15)
                        .all()
                    )
                    if concept_matches:
                        channels_used.append("concept_lexical")
                        candidate_counts["concept_lexical"] = len(concept_matches)
                        for cm in concept_matches:
                            _add_cand(_chunk_to_candidate(cm, "concept_lexical", raw_score=0.60))

                # Compute query embedding once for multi-signal reranking
                query_embedding = await self.rag_service.embedding_service.get_embedding(clean_text)

                # Rerank Pass 1 & 1-hop cross-file callee/import relationship expansion
                initial_reranked = [
                    score_candidate_multi_signal(
                        c,
                        analysis,
                        query_embedding=query_embedding,
                        embedding_service=self.rag_service.embedding_service,
                    )
                    for c in collected_by_key.values()
                ]
                initial_reranked.sort(key=lambda x: float(x.get("rerank_score") or 0.0), reverse=True)

                strong_seeds = [
                    c for c in initial_reranked[:4]
                    if (c.get("evidence_signals") or {}).get("is_meaningful_match") or float(c.get("rerank_score") or 0.0) >= 0.25
                ]
                if strong_seeds:
                    callee_syms = extract_called_or_imported_symbols(strong_seeds, limit=6)
                    rel_count = 0
                    for csym in callee_syms:
                        if csym in analysis.explicit_symbols:
                            continue
                        rel_filters = [
                            CodeChunk.content.ilike(f"%def {csym}%"),
                            CodeChunk.content.ilike(f"%async def {csym}%"),
                            CodeChunk.content.ilike(f"%class {csym}%"),
                            CodeChunk.content.ilike(f"%function {csym}%"),
                            CodeChunk.content.ilike(f"%const {csym}%"),
                        ]
                        rel_matches = (
                            db.query(CodeChunk)
                            .filter(
                                CodeChunk.repository_id.in_(target_repo_ids),
                                CodeChunk.source_type == "code",
                                or_(*rel_filters),
                            )
                            .limit(2)
                            .all()
                        )
                        sym_re = re.compile(rf"\b{re.escape(csym)}\b")
                        for rm in rel_matches:
                            if sym_re.search(rm.content or ""):
                                _add_cand(_chunk_to_candidate(rm, "code_relationship", raw_score=0.72, relationship_match=True))
                                rel_count += 1
                    if rel_count:
                        channels_used.append("code_relationship")
                        candidate_counts["code_relationship"] = rel_count

                reranked_candidates = [
                    score_candidate_multi_signal(
                        c,
                        analysis,
                        query_embedding=query_embedding,
                        embedding_service=self.rag_service.embedding_service,
                    )
                    for c in collected_by_key.values()
                ]
                reranked_candidates.sort(key=lambda x: float(x.get("rerank_score") or 0.0), reverse=True)
            except Exception as e:
                retrieval_failed = True
                reranked_candidates = []
                logger.warning(f"RAG evidence retrieval failed for conversation {conv.id}: {e}")

        # 4. Pre-Generation Evidence Validation Gate & Citation Construction
        if should_retrieve:
            validation = validate_retrieved_evidence(
                reranked_candidates,
                analysis,
                repository_id=conv.repository_id,
                max_selected=8,
                max_per_file=3,
                token_budget_chars=9600,
            )
            citations, citations_dropped = validate_citations(
                validation.selected_chunks,
                repository_id=conv.repository_id,
                repository_name=None if is_multi_repo else scope_label,
            )
            if not citations:
                evidence_sufficient = False
                if validation.status != "insufficient":
                    validation.status = "insufficient"
            else:
                evidence_sufficient = True
                for c in validation.selected_chunks:
                    chunk_repo_name = (
                        c.get("repository_name")
                        or repo_name_by_id.get(c.get("repository_id"))
                        or (scope_label or "repository")
                    )
                    evidence_blocks.append(
                        f"File: {c.get('file_path')} (lines {c.get('start_line')}-{c.get('end_line')}) in {chunk_repo_name}:\n```\n{(c.get('content') or '')[:1400]}\n```"
                    )
        else:
            citations_dropped = 0
            validation = EvidenceValidationResult(
                status="sufficient" if route_decision.route == "general_ai" else "insufficient",
                selected_chunks=[],
                rejected_chunks=[],
                covered_aspects=[],
                missing_aspects=[] if route_decision.route == "general_ai" else list(analysis.required_aspects),
                contradictions=[],
                reason=route_decision.reason,
                top_score=0.0,
            )
            evidence_sufficient = route_decision.route == "general_ai"

        retrieval_ms = (time.perf_counter() - req_t0) * 1000.0
        context_tokens_est = sum(len(b) for b in evidence_blocks) // 4
        repo_has_indexed_code = has_indexed_repos

        # 5. Hybrid / General / Repository-Grounded Answer Generation
        is_error = False
        response_mode = "ai_answer"
        provider_used: str | None = None
        model_used: str | None = None
        provider_failover = False
        fallback_used = False
        provider_attempts: list[dict[str, Any]] = []
        unverified_refs: list[str] = []
        gen_t0 = time.perf_counter()

        has_specific_code_intent = bool(
            analysis.concept_names
            or analysis.explicit_symbols
            or analysis.explicit_files
            or validation.rejected_chunks
        )

        history_lines = []
        for pm in prior_messages:
            content_snippet = pm.content[:MAX_HISTORY_MSG_LENGTH] + (
                "..." if len(pm.content) > MAX_HISTORY_MSG_LENGTH else ""
            )
            history_lines.append(f"{pm.role.capitalize()}: {content_snippet}")

        turn_trace_id = f"conv-{conv.id}-msg-{user_msg.id}-{uuid.uuid4().hex[:8]}"

        if route_decision.route == "general_ai":
            system_prompt, user_prompt = build_general_ai_prompts(
                query=clean_text,
                history_lines=history_lines,
                has_indexed_repos=has_indexed_repos,
                repo_scope_label=scope_label,
            )
            try:
                llm_res = await self.llm_service.generate(
                    prompt=user_prompt,
                    system_prompt=system_prompt,
                    temperature=0.3,
                    trace_id=turn_trace_id,
                )
                provider_used = llm_res.provider
                model_used = llm_res.model
                provider_failover = bool(llm_res.provider_failover)
                fallback_used = bool(llm_res.fallback_used)
                provider_attempts = [
                    {
                        "provider": a.provider,
                        "model": a.model,
                        "status": a.status,
                        "error_category": a.error_category,
                    }
                    for a in (llm_res.attempts or [])
                ]
                answer_text = llm_res.content
                response_mode = "general_ai"
                evidence_sufficient = True
                citations = []
            except Exception as e:
                is_error = True
                logger.warning(f"General AI generation failed for conversation {conv.id}: {e}")
                provider_attempts = [
                    {
                        "provider": getattr(a, "provider", None),
                        "model": getattr(a, "model", None),
                        "status": getattr(a, "status", "failed"),
                        "error_category": getattr(a, "error_category", None),
                    }
                    for a in (getattr(e, "attempts", None) or [])
                ]
                citations = []
                evidence_sufficient = False
                response_mode = "provider_unavailable"
                answer_text = (
                    "I am currently unable to reach the AI model service (Gemini/Ollama) to answer your question. "
                    "Please verify your API credentials or local Ollama service and try again."
                )

        elif route_decision.route == "repo_grounded" and not has_indexed_repos:
            evidence_sufficient = False
            citations = []
            response_mode = "insufficient_evidence"
            answer_text = format_no_repository_response(
                scope_label if conv.repository_id is not None else None
            )

        elif route_decision.route == "hybrid":
            system_prompt, user_prompt = build_hybrid_prompts(
                repo_full_name=scope_label or "your repository",
                analysis=analysis,
                validation=validation,
                evidence_blocks=evidence_blocks,
                history_lines=history_lines,
                is_multi_repo=is_multi_repo,
                no_indexed_repos=not has_indexed_repos,
            )
            try:
                llm_res = await self.llm_service.generate(
                    prompt=user_prompt,
                    system_prompt=system_prompt,
                    temperature=0.2,
                    trace_id=turn_trace_id,
                )
                provider_used = llm_res.provider
                model_used = llm_res.model
                provider_failover = bool(llm_res.provider_failover)
                fallback_used = bool(llm_res.fallback_used)
                provider_attempts = [
                    {
                        "provider": a.provider,
                        "model": a.model,
                        "status": a.status,
                        "error_category": a.error_category,
                    }
                    for a in (llm_res.attempts or [])
                ]
                if citations:
                    answer_text, unverified_refs = verify_answer_citations(llm_res.content, citations)
                    evidence_sufficient = True
                else:
                    answer_text = llm_res.content
                    evidence_sufficient = False
                response_mode = "hybrid_answer"
            except Exception as e:
                is_error = True
                logger.warning(f"Hybrid AI generation failed for conversation {conv.id}: {e}")
                provider_attempts = [
                    {
                        "provider": getattr(a, "provider", None),
                        "model": getattr(a, "model", None),
                        "status": getattr(a, "status", "failed"),
                        "error_category": getattr(a, "error_category", None),
                    }
                    for a in (getattr(e, "attempts", None) or [])
                ]
                if citations:
                    answer_text, response_mode = format_retrieval_only_fallback(
                        analysis,
                        validation,
                        citations,
                        error_detail=str(e),
                    )
                    if response_mode == "insufficient_evidence":
                        citations = []
                        evidence_sufficient = False
                else:
                    citations = []
                    evidence_sufficient = False
                    response_mode = "provider_unavailable"
                    answer_text = (
                        "I am currently unable to reach the AI model service (Gemini/Ollama) to generate this comparison. "
                        "Please verify your API credentials or local Ollama service and try again."
                    )

        elif (validation.status == "insufficient" or not citations) and not retrieval_failed and repo_has_indexed_code and has_specific_code_intent:
            # Fail closed cleanly when an indexed repository genuinely lacks relevant code
            evidence_sufficient = False
            citations = []
            response_mode = "insufficient_evidence"
            answer_text = format_insufficient_evidence_response(analysis, validation)

        else:
            system_prompt, user_prompt = build_grounded_prompts(
                repo_full_name=scope_label or "repository",
                analysis=analysis,
                validation=validation,
                citations=citations,
                evidence_blocks=evidence_blocks,
                history_lines=history_lines,
                is_multi_repo=is_multi_repo,
            )

            try:
                llm_res = await self.llm_service.generate(
                    prompt=user_prompt,
                    system_prompt=system_prompt,
                    temperature=0.1 if solution_mode else 0.2,
                    trace_id=turn_trace_id,
                )
                provider_used = llm_res.provider
                model_used = llm_res.model
                provider_failover = bool(llm_res.provider_failover)
                fallback_used = bool(llm_res.fallback_used)
                provider_attempts = [
                    {
                        "provider": a.provider,
                        "model": a.model,
                        "status": a.status,
                        "error_category": a.error_category,
                    }
                    for a in (llm_res.attempts or [])
                ]
                if not citations:
                    answer_text = llm_res.content
                    response_mode = "insufficient_evidence"
                    evidence_sufficient = False
                else:
                    answer_text, unverified_refs = verify_answer_citations(llm_res.content, citations)
                    if validation.status == "partial":
                        response_mode = "partial_answer"
                    elif validation.status == "contradictory":
                        response_mode = "contradictory_evidence"
                    else:
                        response_mode = "ai_answer"
            except Exception as e:
                is_error = True
                logger.warning(f"LLM generation failed for conversation {conv.id}: {e}")
                provider_attempts = [
                    {
                        "provider": getattr(a, "provider", None),
                        "model": getattr(a, "model", None),
                        "status": getattr(a, "status", "failed"),
                        "error_category": getattr(a, "error_category", None),
                    }
                    for a in (getattr(e, "attempts", None) or [])
                ]
                if citations:
                    answer_text, response_mode = format_retrieval_only_fallback(
                        analysis,
                        validation,
                        citations,
                        error_detail=str(e),
                    )
                    if response_mode == "insufficient_evidence":
                        citations = []
                        evidence_sufficient = False
                else:
                    citations = []
                    evidence_sufficient = False
                    response_mode = "provider_unavailable"
                    answer_text = (
                        "I couldn't find sufficiently relevant code evidence in this repository to answer this question reliably. "
                        "I am currently unable to reach the AI model service (Gemini/Ollama). "
                        "Please verify your API credentials or local Ollama service and try again."
                    )

        gen_ms = (time.perf_counter() - gen_t0) * 1000.0
        total_ms = (time.perf_counter() - req_t0) * 1000.0

        rejected_reasons: dict[str, int] = {}
        for rej in validation.rejected_chunks:
            r_reason = str(rej.get("reason") or "filtered")
            rejected_reasons[r_reason] = rejected_reasons.get(r_reason, 0) + 1

        get_chat_telemetry().record(
            ChatTelemetryEvent(
                timestamp=time.time(),
                conversation_id=conv.id,
                repository_id=conv.repository_id,
                original_query=clean_text,
                processed_query=analysis.processed_query,
                question_category=analysis.question_category,
                retrieval_channels=tuple(channels_used),
                candidate_counts=candidate_counts,
                top_scores=[round(float(c.get("rerank_score") or 0.0), 4) for c in reranked_candidates[:5]],
                selected_count=len(validation.selected_chunks),
                rejected_count=len(validation.rejected_chunks),
                rejected_reasons=rejected_reasons,
                context_tokens_est=context_tokens_est,
                evidence_status=validation.status,
                insufficient_evidence=(validation.status == "insufficient" or not citations),
                response_mode=response_mode,
                provider_attempts=provider_attempts,
                provider_failover=provider_failover,
                citation_valid_count=len(citations),
                citation_dropped_count=citations_dropped,
                retrieval_latency_ms=round(retrieval_ms, 2),
                generation_latency_ms=round(gen_ms, 2),
                total_latency_ms=round(total_ms, 2),
            )
        )

        # 6. Post-generation patch extraction and validation
        extracted_patch = extract_patch_from_text(answer_text) if not is_error and citations else None
        patch_validation_data = None
        if extracted_patch:
            try:
                val_res = validate_unified_diff(
                    patch_str=extracted_patch,
                    evidence=citations,
                )
                patch_validation_data = val_res.model_dump()
            except Exception as pe:
                logger.warning(f"Patch validation encountered an error: {pe}")
                patch_validation_data = {
                    "is_valid": False,
                    "error_message": f"Validation error: {pe}",
                    "language": "python",
                }

        # 7. Persist assistant message with verified citations, response_mode, and patch validation in metadata
        assistant_msg = ChatMessage(
            conversation_id=conv.id,
            role="assistant",
            content=answer_text,
            message_metadata={
                "citations": citations,
                "evidence_sufficient": evidence_sufficient and not is_error,
                "is_error": is_error,
                "response_mode": response_mode,
                "query_route": route_decision.route,
                "evidence_status": validation.status,
                "question_category": analysis.question_category,
                "missing_aspects": validation.missing_aspects,
                "contradictions": validation.contradictions,
                "provider_used": provider_used,
                "model_used": model_used,
                "provider_failover": provider_failover,
                "fallback_used": fallback_used,
                "unverified_references": unverified_refs,
                "repository_id": conv.repository_id,
                "repository_name": repo_full_name,
                "has_patch": bool(extracted_patch),
                "patch_validation": patch_validation_data,
            },
            created_at=datetime.now(timezone.utc),
        )
        db.add(assistant_msg)
        conv.updated_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(assistant_msg)

        return user_msg, assistant_msg
