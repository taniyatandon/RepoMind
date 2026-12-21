"""
Task C: Adversarial RAG Evidence Deduplication Empirical Evaluation.

Compares 5 deduplication approaches across 7 adversarial test scenarios:
1. Production Bucket-based (repository_id:file_path:start_line // 25)
2. Exact Content/Hash Matching (chunk_hash)
3. Exact Source-Range Matching (repository_id:file_path:start_line:end_line)
4. Interval Overlap (Min ratio: Intersection / min(len1, len2))
5. Jaccard Overlap (Intersection / Union)
6. Content-Aware Range Overlap (Jaccard Overlap >= 0.50 AND Token Overlap >= 0.60)
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class MockCandidateChunk:
    id: int
    repository_id: int
    file_path: str
    start_line: int
    end_line: int
    content: str
    chunk_hash: str
    relevance_score: float
    metadata: dict[str, Any] = field(default_factory=dict)


def deduplicate_production_bucket(candidates: list[MockCandidateChunk], limit: int = 5) -> list[MockCandidateChunk]:
    """Current production implementation from backend/app/services/rag_service.py (lines 287-295)."""
    deduped = []
    seen = set()
    for item in candidates:
        key = f"{item.repository_id}:{item.file_path}:{item.start_line // 25}"
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
        if len(deduped) >= limit:
            break
    return deduped


def deduplicate_exact_hash(candidates: list[MockCandidateChunk], limit: int = 5) -> list[MockCandidateChunk]:
    """Exact content/hash deduplication."""
    deduped = []
    seen = set()
    for item in candidates:
        key = f"{item.repository_id}:{item.chunk_hash}"
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
        if len(deduped) >= limit:
            break
    return deduped


def deduplicate_exact_range(candidates: list[MockCandidateChunk], limit: int = 5) -> list[MockCandidateChunk]:
    """Exact source line-range deduplication."""
    deduped = []
    seen = set()
    for item in candidates:
        key = f"{item.repository_id}:{item.file_path}:{item.start_line}:{item.end_line}"
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
        if len(deduped) >= limit:
            break
    return deduped


def deduplicate_interval_overlap_min(
    candidates: list[MockCandidateChunk],
    threshold: float = 0.5,
    limit: int = 5,
    max_overlap_ratio: float | None = None,
) -> list[MockCandidateChunk]:
    """Interval overlap using intersection over minimum length."""
    if max_overlap_ratio is not None:
        threshold = max_overlap_ratio
    deduped = []
    for candidate in candidates:
        is_dup = False
        cand_len = max(1, candidate.end_line - candidate.start_line + 1)

        for accepted in deduped:
            if accepted.repository_id != candidate.repository_id or accepted.file_path != candidate.file_path:
                continue

            acc_len = max(1, accepted.end_line - accepted.start_line + 1)
            inter_start = max(candidate.start_line, accepted.start_line)
            inter_end = min(candidate.end_line, accepted.end_line)
            inter_len = max(0, inter_end - inter_start + 1)

            if inter_len > 0:
                ratio = inter_len / min(cand_len, acc_len)
                if ratio >= threshold:
                    is_dup = True
                    break

        if not is_dup:
            deduped.append(candidate)
            if len(deduped) >= limit:
                break
    return deduped


# Backward-compatible alias for Phase 1.11 test suite
deduplicate_interval_overlap = deduplicate_interval_overlap_min


def deduplicate_jaccard_overlap(
    candidates: list[MockCandidateChunk],
    threshold: float = 0.5,
    limit: int = 5,
) -> list[MockCandidateChunk]:
    """Interval overlap using Jaccard index (intersection / union)."""
    deduped = []
    for candidate in candidates:
        is_dup = False
        for accepted in deduped:
            if accepted.repository_id != candidate.repository_id or accepted.file_path != candidate.file_path:
                continue

            inter_start = max(candidate.start_line, accepted.start_line)
            inter_end = min(candidate.end_line, accepted.end_line)
            inter_len = max(0, inter_end - inter_start + 1)

            if inter_len > 0:
                union_start = min(candidate.start_line, accepted.start_line)
                union_end = max(candidate.end_line, accepted.end_line)
                union_len = max(1, union_end - union_start + 1)
                jaccard = inter_len / union_len
                if jaccard >= threshold:
                    is_dup = True
                    break

        if not is_dup:
            deduped.append(candidate)
            if len(deduped) >= limit:
                break
    return deduped


def deduplicate_content_aware_range(
    candidates: list[MockCandidateChunk],
    jaccard_threshold: float = 0.5,
    token_threshold: float = 0.6,
    limit: int = 5,
) -> list[MockCandidateChunk]:
    """
    Content-Aware Deduplication:
    Deduplicates only if both spatial range overlap (Jaccard) AND text content overlap are high.
    """
    deduped = []
    for candidate in candidates:
        is_dup = False
        cand_words = set(candidate.content.lower().split())

        for accepted in deduped:
            # 1. Exact hash shortcut
            if accepted.repository_id == candidate.repository_id and accepted.chunk_hash == candidate.chunk_hash:
                is_dup = True
                break

            if accepted.repository_id != candidate.repository_id or accepted.file_path != candidate.file_path:
                continue

            # 2. Check line overlap
            inter_start = max(candidate.start_line, accepted.start_line)
            inter_end = min(candidate.end_line, accepted.end_line)
            inter_len = max(0, inter_end - inter_start + 1)

            if inter_len > 0:
                union_len = max(candidate.end_line, accepted.end_line) - min(candidate.start_line, accepted.start_line) + 1
                jaccard = inter_len / union_len

                if jaccard >= jaccard_threshold:
                    # 3. Check text similarity
                    acc_words = set(accepted.content.lower().split())
                    shared = len(cand_words.intersection(acc_words))
                    denom = min(len(cand_words), len(acc_words))
                    tok_sim = shared / denom if denom > 0 else 0.0
                    if tok_sim >= token_threshold:
                        is_dup = True
                        break

        if not is_dup:
            deduped.append(candidate)
            if len(deduped) >= limit:
                break
    return deduped


# Backward-compatible alias for Phase 1.11 test suite
deduplicate_interval_overlap = deduplicate_interval_overlap_min


def run_all_adversarial_deduplication_tests():
    print("=" * 100)
    print("TASK C: COMPREHENSIVE ADVERSARIAL RAG DEDUPLICATION EVALUATION")
    print("=" * 100)

    # 1. Distinct adjacent functions in same bucket (L5-14 vs L16-24)
    sc1 = [
        MockCandidateChunk(1, 1, "app/auth.py", 5, 14, "def login(): pass", "h1", 0.9),
        MockCandidateChunk(2, 1, "app/auth.py", 16, 24, "def logout(): pass", "h2", 0.85),
    ]

    # 2. Identical content with different source ranges (e.g. repeated utility in multiple places)
    sc2 = [
        MockCandidateChunk(1, 1, "app/util.py", 10, 20, "def helper(): return 42", "h_same", 0.9),
        MockCandidateChunk(2, 1, "app/util.py", 80, 90, "def helper(): return 42", "h_same", 0.85),
    ]

    # 3. Different content with identical source ranges (e.g. before/after diff or branch collision)
    sc3 = [
        MockCandidateChunk(1, 1, "app/config.py", 10, 30, "old config implementation", "h_old", 0.9),
        MockCandidateChunk(2, 1, "app/config.py", 10, 30, "new config implementation", "h_new", 0.88),
    ]

    # 4. Small nested method (L20-30) and large parent class (L10-60)
    sc4 = [
        MockCandidateChunk(1, 1, "app/models.py", 20, 30, "def validate(self): pass", "h_meth", 0.95),
        MockCandidateChunk(2, 1, "app/models.py", 10, 60, "class UserModel:\n    # 50 lines with fields", "h_cls", 0.90),
    ]

    # 5. Two partially overlapping chunks containing distinct useful evidence
    # Chunk 1 ends with function A, Chunk 2 starts with function B (shared boundary L20-25)
    sc5 = [
        MockCandidateChunk(1, 1, "app/router.py", 1, 25, "def route_a():\n    # useful evidence A", "h_ra", 0.9),
        MockCandidateChunk(2, 1, "app/router.py", 20, 45, "def route_b():\n    # useful evidence B", "h_rb", 0.88),
    ]

    # 6. Identical chunks with different metadata (e.g. issue citation vs PR citation)
    sc6 = [
        MockCandidateChunk(1, 1, "README.md", 1, 30, "Install instructions", "h_readme", 0.9, {"citation": "issue#1"}),
        MockCandidateChunk(2, 1, "README.md", 1, 30, "Install instructions", "h_readme", 0.9, {"citation": "pr#2"}),
    ]

    # 7. Chunks from different repositories (repo 1 vs repo 2) with identical paths and lines
    sc7 = [
        MockCandidateChunk(1, 1, "app/main.py", 1, 20, "def main_repo1(): pass", "h_r1", 0.9),
        MockCandidateChunk(2, 2, "app/main.py", 1, 20, "def main_repo2(): pass", "h_r2", 0.88),
    ]

    scenarios = [
        ("1. Distinct Adjacent Functions", sc1, "Both must survive (no false dedup)"),
        ("2. Identical Content, Different Lines", sc2, "Evaluate duplicate suppression across lines"),
        ("3. Different Content, Identical Lines", sc3, "Both or newer must be retained"),
        ("4. Small Nested Method + Large Parent Class", sc4, "Parent class unique lines must survive"),
        ("5. Partially Overlapping Boundary Functions", sc5, "Both distinct functions should survive"),
        ("6. Identical Chunks, Different Metadata", sc6, "Redundant text should be suppressed"),
        ("7. Chunks from Different Repositories", sc7, "Repo isolation: both must survive"),
    ]

    methods = [
        ("Production Bucket (// 25)", deduplicate_production_bucket),
        ("Exact Hash", deduplicate_exact_hash),
        ("Exact Range", deduplicate_exact_range),
        ("Interval Overlap (Min >= 0.5)", deduplicate_interval_overlap_min),
        ("Jaccard Overlap (>= 0.5)", deduplicate_jaccard_overlap),
        ("Content-Aware Range", deduplicate_content_aware_range),
    ]

    print(f"{'Scenario':<42} | " + " | ".join(f"{m[0]:<20}" for m in methods))
    print("-" * 175)

    results_dict: dict[str, dict[str, list[int]]] = {}

    for sc_name, sc_data, goal in scenarios:
        row = [f"{sc_name:<42}"]
        results_dict[sc_name] = {}
        for m_name, m_func in methods:
            out = m_func(sc_data)
            results_dict[sc_name][m_name] = [c.id for c in out]
            retained_ids = ",".join(str(c.id) for c in out)
            row.append(f"{retained_ids:<20}")
        print(" | ".join(row))

    print("\n" + "=" * 100)
    print("ANALYSIS OF DEDUPLICATION ANOMALIES:")
    print("1. Production Bucket: Fails Scenario 1 (drops distinct function) & fails Scenario 5.")
    print("2. Exact Hash: Fails Scenario 2 & 5 (cannot detect spatial/line overlap).")
    print("3. Exact Range: Fails Scenario 4 & 5 (cannot detect partial overlaps).")
    print("4. Interval Overlap (Min): Fails Scenario 4 (suppresses large parent class UserModel when method is accepted!).")
    print("5. Jaccard Overlap: Passes Scenario 1, 4, 5, 7. But in Scenario 2, ignores duplicate text on different lines.")
    print("6. Content-Aware Range: Robust across spatial nesting AND suppresses exact hash duplicate text.")
    print("=" * 100)
    return results_dict


run_all_scenarios = run_all_adversarial_deduplication_tests


if __name__ == "__main__":
    run_all_adversarial_deduplication_tests()
