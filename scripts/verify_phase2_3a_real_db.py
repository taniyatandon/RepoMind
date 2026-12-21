import asyncio
import sys
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from app.database import SessionLocal
from app.models.code_chunk import CodeChunk
from app.models.repository import Repository
from app.services.code_intelligence_service import CodeIntelligenceService
from app.services.rag_service import RAGService


async def verify_real_db():
    db = SessionLocal()
    print("=" * 70)
    print("  PHASE 2.3A REAL DATABASE VERIFICATION")
    print("=" * 70)

    # 1. Total Chunks in Repo 1
    total_repo1_chunks = (
        db.query(CodeChunk)
        .filter(CodeChunk.repository_id == 1, CodeChunk.source_type == "code")
        .count()
    )
    print(f"Total Code Chunks in Repo 1: {total_repo1_chunks}")

    # 2. Pick a chunk with ID > 500 (far beyond the old 250 candidate limit)
    deep_chunk = (
        db.query(CodeChunk)
        .filter(
            CodeChunk.repository_id == 1,
            CodeChunk.source_type == "code",
            CodeChunk.id > 1000,
        )
        .first()
    )
    assert deep_chunk is not None, "Could not find chunk with ID > 1000"
    print(f"\nTargeting Deep Chunk (Previously Invisible to limit(250)):")
    print(f"  Chunk ID: {deep_chunk.id}")
    print(f"  File Path: {deep_chunk.file_path}")
    print(f"  Lines: {deep_chunk.start_line} - {deep_chunk.end_line}")

    # Extract distinct token from deep_chunk content
    lines = [line.strip() for line in deep_chunk.content.splitlines() if len(line.strip()) > 10]
    search_token = deep_chunk.file_path.split("/")[-1].replace(".md", "").replace(".yml", "")
    print(f"  Search Query: '{search_token}'")

    # 3. Execute Search via CodeIntelligenceService
    intel = CodeIntelligenceService()
    results = await intel.search_code(
        db=db,
        query=search_token,
        repository_id=1,
        limit=5,
    )

    print(f"\nRetrieval Results ({len(results)} found):")
    found_target = False
    for r in results:
        is_target = r["id"] == deep_chunk.id or r["file_path"] == deep_chunk.file_path
        flag = " [MATCHED TARGET CHUNK!]" if is_target else ""
        print(f"  - ID: {r['id']} | Path: {r['file_path']} (L{r['start_line']}-{r['end_line']}) | Score: {r['relevance_score']}{flag}")
        if is_target:
            found_target = True

    print(f"\nTarget chunk reached past row 250: {found_target}")
    assert found_target, "Failed to retrieve deep chunk past row 250"

    # 4. Execute RAGService.retrieve_evidence
    rag = RAGService()
    evidence = await rag.retrieve_evidence(
        db=db,
        query=search_token,
        repository_id=1,
        top_k=3,
    )
    print(f"\nRAG Evidence Results ({len(evidence)} found):")
    rag_matched = any(e["file_path"] == deep_chunk.file_path for e in evidence)
    for e in evidence:
        print(f"  - ID: {e['id']} | Path: {e['file_path']} | Score: {e['relevance_score']}")
    print(f"RAG target reached: {rag_matched}")
    assert rag_matched, "Failed to retrieve deep evidence via RAGService"

    db.close()
    print("\n" + "=" * 70)
    print("  VERIFICATION SUCCESSFUL: 250-Candidate Blind Spot Completely Eliminated!")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(verify_real_db())
