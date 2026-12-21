"""
Real Database Verification Script for Candidate Ordering & Stratified Sampling.
Operates on the actual repomind.db database.
"""

import sys
import os
import time

sys.path.insert(0, os.path.abspath("backend"))

from app.database import SessionLocal
from app.models.code_chunk import CodeChunk
from app.models.repository import Repository
from app.services.rag_service import fetch_candidate_chunks, RAGService
from app.services.embedding_service import EmbeddingService


def main():
    db = SessionLocal()
    try:
        repo = db.query(Repository).filter(Repository.id == 1).first()
        if not repo:
            print("Repository 1 not found in repomind.db")
            return

        total_chunks = db.query(CodeChunk).filter(CodeChunk.repository_id == 1).count()
        code_chunks = db.query(CodeChunk).filter(
            CodeChunk.repository_id == 1,
            CodeChunk.source_type == "code",
        ).count()

        print(f"=== Real Database Verification: {repo.full_name} (ID: {repo.id}) ===")
        print(f"Total Chunks in Repo 1: {total_chunks:,}")
        print(f"Code Chunks in Repo 1: {code_chunks:,}")

        # Verification 1: Ranked Keyword Candidate Selection (Row > 300)
        chunk_query_code = db.query(CodeChunk, Repository.full_name).join(
            Repository, CodeChunk.repository_id == Repository.id
        ).filter(
            CodeChunk.repository_id == 1,
            CodeChunk.source_type == "code",
        )

        t0 = time.time()
        keyword_candidates = fetch_candidate_chunks(
            chunk_query=chunk_query_code,
            query="triage service",
            max_candidates=300,
        )
        t1 = time.time()

        kw_ids = [c[0].id for c in keyword_candidates]
        print(f"\n[Verification 1] Keyword Query: 'triage service'")
        print(f"Candidates Returned: {len(keyword_candidates)} in {t1 - t0:.4f}s")
        print(f"Top 5 Candidate IDs: {kw_ids[:5]}")
        has_deep_chunk = 928 in kw_ids
        print(f"Deep Chunk 928 (> row 300) Retrieved in Candidates: {has_deep_chunk}")
        assert has_deep_chunk, "Deep chunk 928 was expected in candidate pool"

        # Verification 2: Abstract Query Stratified Sampling (Repository-Wide Coverage)
        t0 = time.time()
        abstract_candidates = fetch_candidate_chunks(
            chunk_query=chunk_query_code,
            query="quantum cryptographic Byzantine consensus",
            max_candidates=300,
        )
        t1 = time.time()

        abs_ids = [c[0].id for c in abstract_candidates]
        abs_files = {c[0].file_path for c in abstract_candidates}
        print(f"\n[Verification 2] Abstract Query: 'quantum cryptographic Byzantine consensus'")
        print(f"Candidates Returned: {len(abstract_candidates)} in {t1 - t0:.4f}s")
        print(f"Candidate ID Range: {min(abs_ids)} to {max(abs_ids)}")
        print(f"Distinct Files Covered: {len(abs_files)} files across repository")
        assert len(abs_files) >= 90, f"Expected broad file coverage, got {len(abs_files)}"
        assert max(abs_ids) > 1500, f"Expected deep candidate ID span, got {max(abs_ids)}"

        # Verification 3: Source Type Isolation
        non_code = [c[0] for c in abstract_candidates if c[0].source_type != "code"]
        print(f"\n[Verification 3] Source Type Isolation (source_type == 'code')")
        print(f"Non-code Chunks Leaked: {len(non_code)}")
        assert len(non_code) == 0, "Source type isolation failure"

        print("\nAll Real Database Verification Checks PASSED!")
    finally:
        db.close()


if __name__ == "__main__":
    main()
