from datetime import datetime
import logging
import re
from typing import Any
from sqlalchemy import or_
from sqlalchemy.orm import Session
from app.config import settings
from app.models.code_chunk import CodeChunk
from app.models.issue import Issue
from app.models.issue_analysis import IssueAnalysis
from app.models.repository import Repository
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService
from app.services.rag_service import deduplicate_evidence_chunks, fetch_candidate_chunks

logger = logging.getLogger(__name__)

class CodeIntelligenceService:
    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        llm_service: LLMService | None = None,
        retrieval_coordinator: Any | None = None,
    ):
        self.embedding_service = embedding_service or EmbeddingService()
        self.llm_service = llm_service or LLMService()
        self._retrieval_coordinator = retrieval_coordinator

    def _get_retrieval_coordinator(self):
        if self._retrieval_coordinator is None:
            from app.services.vector_store.retrieval_service import VectorRetrievalCoordinator

            self._retrieval_coordinator = VectorRetrievalCoordinator()
        return self._retrieval_coordinator

    async def search_code(
        self,
        db: Session,
        query: str,
        repository_id: int | None = None,
        limit: int = 6,
        user_id: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Performs semantic & hybrid code retrieval across indexed code chunks.
        Routes via Stage 2D VectorRetrievalCoordinator (`disabled` when QDRANT_ENABLED=false,
        `shadow` default when QDRANT_ENABLED=true, or isolated opt-in `vector_only`).
        """
        clean_q = query.strip()
        if not clean_q:
            return []

        async def _sqlite_search() -> list[dict[str, Any]]:
            # 1. Generate query embedding
            query_emb = await self.embedding_service.get_embedding(clean_q)

            # 2. Query code chunks from database
            chunk_query = db.query(CodeChunk, Repository.full_name).join(
                Repository, CodeChunk.repository_id == Repository.id
            )
            if user_id is not None:
                chunk_query = chunk_query.filter(Repository.user_id == user_id)
            if repository_id:
                chunk_query = chunk_query.filter(CodeChunk.repository_id == repository_id)
            # Guarantee strict code-only scoping for code intelligence search
            chunk_query = chunk_query.filter(CodeChunk.source_type == "code")

            # Intelligent candidate pre-filtering across the entire repository
            candidates = fetch_candidate_chunks(chunk_query, clean_q, max_candidates=300)
            if not candidates:
                return []

            scored_results: list[dict[str, Any]] = []
            for chunk, repo_full_name in candidates:
                score = self.embedding_service.hybrid_relevance_score(
                    query=clean_q,
                    query_embedding=query_emb,
                    content=chunk.content,
                    content_embedding=chunk.embedding,
                    file_path=chunk.file_path,
                )
                # Filter negligible matches
                if score >= 0.12:
                    scored_results.append(
                        {
                            "id": chunk.id,
                            "type": "code_chunk",
                            "repository_id": chunk.repository_id,
                            "repository_name": repo_full_name,
                            "file_path": chunk.file_path,
                            "source_type": "code",
                            "language": chunk.language or "text",
                            "start_line": chunk.start_line,
                            "end_line": chunk.end_line,
                            "content": chunk.content,
                            "relevance_score": score,
                        }
                    )

            # 3. Sort by relevance descending
            scored_results.sort(key=lambda x: x["relevance_score"], reverse=True)

            # 4. Conservative, source-aware deduplication
            return deduplicate_evidence_chunks(scored_results, limit)

        coordinator = self._get_retrieval_coordinator()
        raw_results = await coordinator.execute_retrieval(
            db,
            query=clean_q,
            repository_id=repository_id,
            user_id=user_id,
            allowed_repository_ids=None,
            limit=limit,
            min_sim=0.12,
            source_types=["code"],
            sqlite_executor=_sqlite_search,
        )
        return [
            {
                "id": item["id"],
                "type": "code_chunk",
                "repository_id": item["repository_id"],
                "repository_name": item["repository_name"],
                "file_path": item["file_path"],
                "language": item.get("language") or "text",
                "start_line": item["start_line"],
                "end_line": item["end_line"],
                "content": item["content"],
                "relevance_score": item["relevance_score"],
            }
            for item in raw_results
        ]

    async def search_investigations(
        self,
        db: Session,
        query: str,
        repository_id: int | None = None,
        limit: int = 5,
        user_id: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Searches previously saved AI investigations (IssueAnalysis records).
        """
        clean_q = query.strip()
        if not clean_q:
            return []

        words = [w.strip() for w in re.split(r"[\s,;]+", clean_q) if len(w.strip()) >= 2]
        if not words:
            words = [clean_q]

        inv_query = (
            db.query(IssueAnalysis, Issue, Repository.full_name)
            .join(Issue, IssueAnalysis.issue_id == Issue.id)
            .join(Repository, Issue.repository_id == Repository.id)
        )

        if repository_id:
            inv_query = inv_query.filter(Issue.repository_id == repository_id)
        if user_id is not None:
            inv_query = inv_query.filter(Repository.user_id == user_id)

        # Match full query phrase or any individual query terms
        conditions = [
            IssueAnalysis.root_cause_hypothesis.ilike(f"%{clean_q}%"),
            IssueAnalysis.patch_explanation.ilike(f"%{clean_q}%"),
            IssueAnalysis.error_type.ilike(f"%{clean_q}%"),
            IssueAnalysis.fix_target_file.ilike(f"%{clean_q}%"),
            Issue.title.ilike(f"%{clean_q}%"),
        ]
        for w in words:
            w_pat = f"%{w}%"
            conditions.extend([
                IssueAnalysis.root_cause_hypothesis.ilike(w_pat),
                IssueAnalysis.patch_explanation.ilike(w_pat),
                IssueAnalysis.error_type.ilike(w_pat),
                IssueAnalysis.fix_target_file.ilike(w_pat),
                Issue.title.ilike(w_pat),
            ])

        candidates = inv_query.filter(or_(*conditions)).all()

        scored_candidates: list[tuple[float, IssueAnalysis, Issue, str]] = []
        for analysis, issue, repo_full_name in candidates:
            haystack = f"{issue.title or ''} {analysis.error_type or ''} {analysis.root_cause_hypothesis or ''} {analysis.fix_target_file or ''} {analysis.patch_explanation or ''}".lower()
            matched_words = sum(1 for w in words if w.lower() in haystack)
            score = matched_words / max(len(words), 1)
            if clean_q.lower() in haystack:
                score += 0.5
            if analysis.confidence:
                score += float(analysis.confidence) * 0.1
            scored_candidates.append((score, analysis, issue, repo_full_name))

        scored_candidates.sort(key=lambda x: x[0], reverse=True)
        top_matches = scored_candidates[:limit]

        results: list[dict[str, Any]] = []
        for _, analysis, issue, repo_full_name in top_matches:
            results.append(
                {
                    "id": analysis.id,
                    "type": "investigation",
                    "issue_id": issue.id,
                    "issue_number": issue.issue_number,
                    "issue_title": issue.title,
                    "repository_id": issue.repository_id,
                    "repository_name": repo_full_name,
                    "priority": analysis.priority,
                    "error_type": analysis.error_type or "Analysis",
                    "root_cause_hypothesis": analysis.root_cause_hypothesis or analysis.patch_explanation,
                    "fix_target_file": analysis.fix_target_file,
                    "confidence": analysis.confidence,
                    "analyzed_at": analysis.analyzed_at.isoformat() if analysis.analyzed_at else None,
                }
            )

        return results

    async def explain_code(
        self,
        db: Session,
        query: str,
        repository_id: int | None = None,
        user_id: int | None = None,
    ) -> dict[str, Any]:
        """
        Generates an evidence-grounded AI explanation based strictly on retrieved code chunks
        using the RAG LLM pipeline (Ollama with Llama as primary, Gemini as automatic fallback).
        """
        clean_q = query.strip()
        if not clean_q:
            return {
                "query": query,
                "answer": "Please provide a query about the repository code.",
                "evidence_sufficient": False,
                "citations": [],
                "supporting_chunks": [],
            }

        # 1. Retrieve top 4 code chunks
        chunks = await self.search_code(db, clean_q, repository_id=repository_id, limit=4, user_id=user_id)

        if not chunks or (chunks and chunks[0]["relevance_score"] < 0.15):
            return {
                "query": clean_q,
                "answer": f"No relevant source code evidence was found in the indexed repository files for: \"{clean_q}\". Make sure the repository code has been indexed.",
                "evidence_sufficient": False,
                "citations": [],
                "supporting_chunks": [],
            }

        # 2. Build verified citations strictly referring to actual retrieved chunks
        citations = [
            {
                "file_path": c["file_path"],
                "start_line": c["start_line"],
                "end_line": c["end_line"],
                "language": c["language"],
                "repository_name": c["repository_name"],
                "snippet": c["content"][:280] + ("..." if len(c["content"]) > 280 else ""),
            }
            for c in chunks
        ]

        # 3. Generate answer via RAG LLM (Ollama -> Gemini fallback)
        try:
            answer = await self._generate_rag_grounded_answer(clean_q, chunks)
            return {
                "query": clean_q,
                "answer": answer,
                "evidence_sufficient": True,
                "citations": citations,
                "supporting_chunks": chunks,
            }
        except Exception as e:
            logger.warning(f"RAG LLM explanation failed: {e}. Falling back to deterministic synthesis.")
            answer = self._synthesize_grounded_answer(clean_q, chunks)
            return {
                "query": clean_q,
                "answer": answer,
                "evidence_sufficient": True,
                "citations": citations,
                "supporting_chunks": chunks,
            }

    async def _generate_rag_grounded_answer(self, query: str, chunks: list[dict[str, Any]]) -> str:
        """Grounds code explanation via Ollama primary / Gemini fallback."""
        context_blocks = []
        for c in chunks:
            context_blocks.append(
                f"File: {c['file_path']} (lines {c['start_line']}-{c['end_line']}) in {c['repository_name']}:\n```\n{c['content'][:1500]}\n```"
            )
        context_str = "\n\n".join(context_blocks)

        prompt = (
            f"You are RepoMind's AI Code Intelligence Engine. Answer the user query strictly using the following retrieved code evidence.\n"
            f"Do not invent file paths, functions, or line numbers. If the evidence is insufficient, clearly say so.\n\n"
            f"Evidence:\n{context_str}\n\n"
            f"User Question: {query}\n\n"
            f"Provide a concise, professional markdown answer citing the exact file paths and line ranges."
        )

        res = await self.llm_service.generate(
            prompt=prompt,
            system_prompt="You are a code intelligence assistant. Be concise and strictly factual. Cite sources.",
            temperature=0.2,
        )
        return res.content

    def _synthesize_grounded_answer(self, query: str, chunks: list[dict[str, Any]]) -> str:
        """
        Synthesizes a grounded explanation directly from retrieved code chunks without hallucinating.
        """
        primary = chunks[0]
        file_path = primary["file_path"]
        lines = f"{primary['start_line']}–{primary['end_line']}"
        repo = primary["repository_name"]

        # Extract function or class signatures
        signatures: list[str] = []
        for line in primary["content"].splitlines():
            line_str = line.strip()
            if line_str.startswith(("def ", "class ", "async def ", "export function ", "export const ", "interface ", "struct ")):
                signatures.append(line_str.split(":", 1)[0].split("{", 1)[0].strip())

        explanation_lines = [
            f"Based on source code retrieved from **`{repo}`**, the functionality for **\"{query}\"** is implemented in [`{file_path}` (L{lines})].",
            "",
        ]

        if signatures:
            explanation_lines.append("**Key components and signatures:**")
            for sig in signatures[:3]:
                explanation_lines.append(f"- `{sig}`")
            explanation_lines.append("")

        if len(chunks) > 1:
            explanation_lines.append("**Additional supporting references:**")
            for c in chunks[1:]:
                explanation_lines.append(f"- [`{c['file_path']}` (L{c['start_line']}–{c['end_line']})] in `{c['repository_name']}`")
            explanation_lines.append("")

        explanation_lines.append(
            "_All statements above are grounded in retrieved source code snippets. Inspect the supporting citations below for exact implementations._"
        )

        return "\n".join(explanation_lines)

    async def generate_draft_reply(
        self,
        db: Session,
        issue: Issue,
        user_id: int | None = None,
    ) -> dict[str, Any]:
        """
        Generates a suggested issue reply based on retrieved repository evidence.
        Always marked as a draft; never modifies GitHub issues.
        """
        # Retrieve relevant code chunks
        chunks = await self.search_code(
            db=db,
            query=f"{issue.title} {issue.body or ''}"[:300],
            repository_id=issue.repository_id,
            limit=3,
            user_id=user_id,
        )

        context_lines = []
        for c in chunks:
            context_lines.append(f"- `{c['file_path']}` (L{c['start_line']}-{c['end_line']})")

        context_str = "\n".join(context_lines) if context_lines else "No specific source file identified."

        prompt = f"""You are a helpful open-source maintainer responding to an issue on GitHub.
Draft a polite, professional, and evidence-grounded response to this issue.

Issue #{issue.issue_number}: {issue.title}
Reported by: {issue.author or 'Contributor'}
Content:
{issue.body or 'No description provided.'}

Relevant repository files:
{context_str}

Guidelines:
- Thank the contributor for their report.
- Mention relevant files to inspect or next steps.
- If more information (e.g. minimal reproduction or logs) is needed, politely ask.
- Keep the response constructive, concise, and clear.
- This is a draft proposal for the maintainer to review."""

        resp = await self.llm_service.generate(prompt=prompt)
        return {
            "issue_id": issue.id,
            "issue_number": issue.issue_number,
            "draft_reply": resp.content,
            "is_draft": True,
            "referenced_files": [c["file_path"] for c in chunks],
            "provider": resp.provider,
            "model": resp.model,
        }
