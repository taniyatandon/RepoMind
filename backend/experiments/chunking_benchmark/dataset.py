"""
Expanded Benchmark Dataset & Ground Truth for RepoMind Chunking Experiment.

PHASE 1.5 EXPANSION SPECIFICATION:
- Corpus: 16 verified repository files (~120.4 KB, 3,110 lines) across Python services,
  routers, models, schemas, TypeScript client, React components, JSON configuration,
  and Markdown documentation.
- Positive Queries: 42 manually verified queries across 7 distinct technical categories.
  Each positive query maps to an independently verified source file, exact line range,
  and key required identifier tokens.
- Negative Control Queries: 20 unanswerable queries targeting technologies and paradigms
  genuinely absent across the entire repository.
- Total Queries: 62 queries.
"""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class GroundTruthTarget:
    target_id: str
    file_path: str
    target_name: str
    expected_start_line: int
    expected_end_line: int
    key_identifiers: list[str]
    description: str = ""


@dataclass
class BenchmarkQuery:
    query_id: str
    category: str
    query_text: str
    has_ground_truth: bool
    targets: list[GroundTruthTarget] = field(default_factory=list)
    description: str = ""
    negative_control_reason: str = ""

    def match_target(
        self, retrieved_file: str, start_line: int, end_line: int, content: str
    ) -> GroundTruthTarget | None:
        """
        Determines if a retrieved chunk matches any ground truth target.
        Returns the matching GroundTruthTarget instance (or None).
        Used by the engine to deduplicate multiple chunks matching the same target.
        """
        if not self.has_ground_truth or not self.targets:
            return None

        norm_retrieved_path = retrieved_file.replace("\\", "/").lstrip("/")

        for target in self.targets:
            norm_target_path = target.file_path.replace("\\", "/").lstrip("/")
            if not (norm_retrieved_path.endswith(norm_target_path) or norm_target_path.endswith(norm_retrieved_path)):
                continue

            overlap_start = max(start_line, target.expected_start_line)
            overlap_end = min(end_line, target.expected_end_line)
            has_line_overlap = overlap_start <= overlap_end

            matches_identifiers = all(
                ident.lower() in content.lower() for ident in target.key_identifiers
            )

            if has_line_overlap or matches_identifiers:
                return target

        return None

    def is_match(self, retrieved_file: str, start_line: int, end_line: int, content: str) -> bool:
        return self.match_target(retrieved_file, start_line, end_line, content) is not None


def get_benchmark_corpus(repo_root: Path) -> dict[str, str]:
    """
    Loads identical representative corpus files across the repository.
    All 16 files have been verified to exist with exact byte sizes and line counts.
    """
    corpus_relative_paths = [
        "backend/app/services/embedding_service.py",
        "backend/app/services/code_indexing_service.py",
        "backend/app/services/github_client.py",
        "backend/app/services/llm_service.py",
        "backend/app/routers/auth.py",
        "backend/app/routers/repositories.py",
        "backend/app/routers/issues.py",
        "backend/app/routers/search.py",
        "backend/app/models/code_chunk.py",
        "backend/app/models/issue_analysis.py",
        "backend/app/security.py",
        "backend/app/config.py",
        "frontend/src/api.ts",
        "frontend/src/components/Navbar.tsx",
        "frontend/package.json",
        "README.md",
    ]

    corpus: dict[str, str] = {}
    for rel_path in corpus_relative_paths:
        full_path = repo_root / rel_path
        if full_path.exists():
            corpus[rel_path] = full_path.read_text(encoding="utf-8")
        else:
            raise FileNotFoundError(f"Corpus file not found: {full_path}")

    return corpus


def get_benchmark_queries() -> list[BenchmarkQuery]:
    """
    Manually verified query dataset across 7 positive categories + negative controls.
    42 Positive Queries + 20 Negative Controls = 62 Total Queries.
    """
    return [
        # ====================================================================
        # Category 1: Function Lookup (6 queries)
        # ====================================================================
        BenchmarkQuery(
            query_id="FUNC-01",
            category="Function Lookup",
            query_text="split camelCase and snake_case into sub-tokens and concepts",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-FUNC-01",
                    file_path="backend/app/services/embedding_service.py",
                    target_name="split_code_identifiers",
                    expected_start_line=32,
                    expected_end_line=69,
                    key_identifiers=["split_code_identifiers", "camel_parts", "CONCEPT_MAP"],
                )
            ],
            description="Locates code identifier tokenizer function.",
        ),
        BenchmarkQuery(
            query_id="FUNC-02",
            category="Function Lookup",
            query_text="verify plain password against hashed password with pwdlib",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-FUNC-02",
                    file_path="backend/app/security.py",
                    target_name="verify_password",
                    expected_start_line=14,
                    expected_end_line=18,
                    key_identifiers=["verify_password", "password_hash.verify"],
                )
            ],
            description="Locates password verification function.",
        ),
        BenchmarkQuery(
            query_id="FUNC-03",
            category="Function Lookup",
            query_text="create access token with expires delta and jwt encode",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-FUNC-03",
                    file_path="backend/app/security.py",
                    target_name="create_access_token",
                    expected_start_line=20,
                    expected_end_line=33,
                    key_identifiers=["create_access_token", "jwt.encode", "JWT_SECRET_KEY"],
                )
            ],
            description="Locates access token creation function.",
        ),
        BenchmarkQuery(
            query_id="FUNC-04",
            category="Function Lookup",
            query_text="get repository tree recursively using github git trees api",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-FUNC-04",
                    file_path="backend/app/services/github_client.py",
                    target_name="get_repository_tree",
                    expected_start_line=383,
                    expected_end_line=402,
                    key_identifiers=["get_repository_tree", "git/trees", "recursive=1"],
                )
            ],
            description="Locates GitHub tree retrieval function.",
        ),
        BenchmarkQuery(
            query_id="FUNC-05",
            category="Function Lookup",
            query_text="fetch raw text file content from github raw url",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-FUNC-05",
                    file_path="backend/app/services/github_client.py",
                    target_name="get_file_content",
                    expected_start_line=404,
                    expected_end_line=418,
                    key_identifiers=["get_file_content", "raw.githubusercontent.com"],
                )
            ],
            description="Locates raw file content downloader function.",
        ),
        BenchmarkQuery(
            query_id="FUNC-06",
            category="Function Lookup",
            query_text="extract json from text response with markdown fencing regex",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-FUNC-06",
                    file_path="backend/app/services/llm_service.py",
                    target_name="extract_json_from_text",
                    expected_start_line=29,
                    expected_end_line=53,
                    key_identifiers=["extract_json_from_text", "json.loads", "fence_match"],
                )
            ],
            description="Locates JSON parser helper extracting structured blocks from text.",
        ),

        # ====================================================================
        # Category 2: Class Lookup (6 queries)
        # ====================================================================
        BenchmarkQuery(
            query_id="CLASS-01",
            category="Class Lookup",
            query_text="HybridEmbeddingProvider zero-dependency deterministic vector class",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-CLASS-01",
                    file_path="backend/app/services/embedding_service.py",
                    target_name="HybridEmbeddingProvider",
                    expected_start_line=72,
                    expected_end_line=109,
                    key_identifiers=["class HybridEmbeddingProvider", "embed_text", "EMBEDDING_DIM"],
                )
            ],
            description="Locates the hybrid deterministic embedding provider class.",
        ),
        BenchmarkQuery(
            query_id="CLASS-02",
            category="Class Lookup",
            query_text="class Settings BaseSettings environment variables configuration",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-CLASS-02",
                    file_path="backend/app/config.py",
                    target_name="Settings",
                    expected_start_line=10,
                    expected_end_line=65,
                    key_identifiers=["class Settings(BaseSettings)", "DATABASE_URL", "JWT_SECRET_KEY"],
                )
            ],
            description="Locates application settings class.",
        ),
        BenchmarkQuery(
            query_id="CLASS-03",
            category="Class Lookup",
            query_text="class GitHubClient httpx rest api token authentication",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-CLASS-03",
                    file_path="backend/app/services/github_client.py",
                    target_name="GitHubClient",
                    expected_start_line=26,
                    expected_end_line=63,
                    key_identifiers=["class GitHubClient", "BASE_URL", "api.github.com"],
                )
            ],
            description="Locates GitHub REST API client class.",
        ),
        BenchmarkQuery(
            query_id="CLASS-04",
            category="Class Lookup",
            query_text="class LLMService unified ollama primary and gemini fallback",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-CLASS-04",
                    file_path="backend/app/services/llm_service.py",
                    target_name="LLMService",
                    expected_start_line=55,
                    expected_end_line=90,
                    key_identifiers=["class LLMService", "primary_provider", "fallback_provider"],
                )
            ],
            description="Locates unified LLM provider service class.",
        ),
        BenchmarkQuery(
            query_id="CLASS-05",
            category="Class Lookup",
            query_text="class CodeChunk Base table code_chunks embedding json",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-CLASS-05",
                    file_path="backend/app/models/code_chunk.py",
                    target_name="CodeChunk",
                    expected_start_line=7,
                    expected_end_line=37,
                    key_identifiers=["class CodeChunk(Base)", "__tablename__ = \"code_chunks\"", "embedding"],
                )
            ],
            description="Locates CodeChunk SQLAlchemy ORM model class.",
        ),
        BenchmarkQuery(
            query_id="CLASS-06",
            category="Class Lookup",
            query_text="class IssueAnalysis Base table issue_analyses root_cause_hypothesis",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-CLASS-06",
                    file_path="backend/app/models/issue_analysis.py",
                    target_name="IssueAnalysis",
                    expected_start_line=17,
                    expected_end_line=60,
                    key_identifiers=["class IssueAnalysis(Base)", "__tablename__ = \"issue_analyses\"", "root_cause_hypothesis"],
                )
            ],
            description="Locates IssueAnalysis SQLAlchemy ORM model class.",
        ),

        # ====================================================================
        # Category 3: API Endpoint Investigation (6 queries)
        # ====================================================================
        BenchmarkQuery(
            query_id="API-01",
            category="API Endpoint Investigation",
            query_text="POST /register new user registration endpoint",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-API-01",
                    file_path="backend/app/routers/auth.py",
                    target_name="register",
                    expected_start_line=15,
                    expected_end_line=34,
                    key_identifiers=["@router.post(\"/register\"", "Email already registered"],
                )
            ],
            description="Locates user registration endpoint handler.",
        ),
        BenchmarkQuery(
            query_id="API-02",
            category="API Endpoint Investigation",
            query_text="POST /login user login bearer token generation",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-API-02",
                    file_path="backend/app/routers/auth.py",
                    target_name="login",
                    expected_start_line=35,
                    expected_end_line=56,
                    key_identifiers=["@router.post(\"/login\"", "create_access_token"],
                )
            ],
            description="Locates user login endpoint handler.",
        ),
        BenchmarkQuery(
            query_id="API-03",
            category="API Endpoint Investigation",
            query_text="POST /repositories add repository background ingestion 202 accepted",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-API-03",
                    file_path="backend/app/routers/repositories.py",
                    target_name="add_repository",
                    expected_start_line=20,
                    expected_end_line=44,
                    key_identifiers=["@router.post(\"\", response_model=RepoIngestAccepted", "HTTP_202_ACCEPTED"],
                )
            ],
            description="Locates repository addition and ingestion enqueue endpoint.",
        ),
        BenchmarkQuery(
            query_id="API-04",
            category="API Endpoint Investigation",
            query_text="GET /repositories/{repo_id}/issues paginated issues status label filter",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-API-04",
                    file_path="backend/app/routers/issues.py",
                    target_name="get_repository_issues",
                    expected_start_line=25,
                    expected_end_line=60,
                    key_identifiers=["/repositories/{repo_id}/issues", "PaginatedIssuesResponse", "status_filter"],
                )
            ],
            description="Locates repository issues querying endpoint.",
        ),
        BenchmarkQuery(
            query_id="API-05",
            category="API Endpoint Investigation",
            query_text="GET /search global search across repositories issues and code chunks",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-API-05",
                    file_path="backend/app/routers/search.py",
                    target_name="global_search",
                    expected_start_line=30,
                    expected_end_line=55,
                    key_identifiers=["@router.get(\"\", response_model=GlobalSearchResponse", "global_search"],
                )
            ],
            description="Locates global search endpoint.",
        ),
        BenchmarkQuery(
            query_id="API-06",
            category="API Endpoint Investigation",
            query_text="GET /me current authenticated user details",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-API-06",
                    file_path="backend/app/routers/auth.py",
                    target_name="read_current_user",
                    expected_start_line=57,
                    expected_end_line=59,
                    key_identifiers=["@router.get(\"/me\"", "read_current_user"],
                )
            ],
            description="Locates current user profile endpoint.",
        ),

        # ====================================================================
        # Category 4: Configuration Lookup (6 queries)
        # ====================================================================
        BenchmarkQuery(
            query_id="CONF-01",
            category="Configuration Lookup",
            query_text="JWT_SECRET_KEY ACCESS_TOKEN_EXPIRE_MINUTES algorithm configuration",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-CONF-01",
                    file_path="backend/app/config.py",
                    target_name="JWT Config",
                    expected_start_line=10,
                    expected_end_line=25,
                    key_identifiers=["JWT_SECRET_KEY", "JWT_ALGORITHM", "ACCESS_TOKEN_EXPIRE_MINUTES"],
                )
            ],
            description="Locates JWT expiration and algorithm configuration settings.",
        ),
        BenchmarkQuery(
            query_id="CONF-02",
            category="Configuration Lookup",
            query_text="EMBEDDING_PROVIDER and CHUNK_SIZE CHUNK_OVERLAP settings",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-CONF-02",
                    file_path="backend/app/config.py",
                    target_name="Chunking Settings",
                    expected_start_line=35,
                    expected_end_line=47,
                    key_identifiers=["EMBEDDING_PROVIDER", "CHUNK_SIZE", "CHUNK_OVERLAP"],
                )
            ],
            description="Locates embedding provider and chunk size configuration.",
        ),
        BenchmarkQuery(
            query_id="CONF-03",
            category="Configuration Lookup",
            query_text="LLM_PRIMARY_PROVIDER ollama and OLLAMA_BASE_URL model settings",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-CONF-03",
                    file_path="backend/app/config.py",
                    target_name="LLM Settings",
                    expected_start_line=24,
                    expected_end_line=34,
                    key_identifiers=["LLM_PRIMARY_PROVIDER", "OLLAMA_BASE_URL", "OLLAMA_MODEL"],
                )
            ],
            description="Locates primary LLM provider and Ollama URL configuration.",
        ),
        BenchmarkQuery(
            query_id="CONF-04",
            category="Configuration Lookup",
            query_text="CORS_ORIGINS allowed local dev hosts 5173 8000",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-CONF-04",
                    file_path="backend/app/config.py",
                    target_name="CORS Settings",
                    expected_start_line=16,
                    expected_end_line=23,
                    key_identifiers=["CORS_ORIGINS", "http://localhost:5173", "http://localhost:8000"],
                )
            ],
            description="Locates CORS origins configuration.",
        ),
        BenchmarkQuery(
            query_id="CONF-05",
            category="Configuration Lookup",
            query_text="npm scripts dev vite build and lucide-react dependencies",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-CONF-05",
                    file_path="frontend/package.json",
                    target_name="Frontend Package Config",
                    expected_start_line=6,
                    expected_end_line=18,
                    key_identifiers=["\"dev\": \"vite\"", "\"lucide-react\"", "\"react\""],
                )
            ],
            description="Locates frontend package.json scripts and dependencies.",
        ),
        BenchmarkQuery(
            query_id="CONF-06",
            category="Configuration Lookup",
            query_text="MAX_INDEXED_FILES_PER_REPO and MAX_FILE_SIZE_BYTES limits",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-CONF-06",
                    file_path="backend/app/config.py",
                    target_name="Indexing Limits",
                    expected_start_line=50,
                    expected_end_line=60,
                    key_identifiers=["MAX_INDEXED_FILES_PER_REPO", "MAX_FILE_SIZE_BYTES"],
                )
            ],
            description="Locates ingestion file count and size limits.",
        ),

        # ====================================================================
        # Category 5: Documentation Retrieval (6 queries)
        # ====================================================================
        BenchmarkQuery(
            query_id="DOC-01",
            category="Documentation Retrieval",
            query_text="Technology Stack & Rationale FastAPI SQLAlchemy SQLite React Vite",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-DOC-01",
                    file_path="README.md",
                    target_name="Tech Stack Table",
                    expected_start_line=5,
                    expected_end_line=20,
                    key_identifiers=["## Technology Stack & Rationale", "FastAPI", "SQLAlchemy 2.0"],
                )
            ],
            description="Locates architecture technology stack documentation table.",
        ),
        BenchmarkQuery(
            query_id="DOC-02",
            category="Documentation Retrieval",
            query_text="Database Initialization python create_tables.py and run_backend.py",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-DOC-02",
                    file_path="README.md",
                    target_name="Setup Guide",
                    expected_start_line=128,
                    expected_end_line=146,
                    key_identifiers=["python create_tables.py", "python run_backend.py"],
                )
            ],
            description="Locates setup guide and initialization instructions.",
        ),
        BenchmarkQuery(
            query_id="DOC-03",
            category="Documentation Retrieval",
            query_text="System Architecture directory structure backend frontend routers",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-DOC-03",
                    file_path="README.md",
                    target_name="Architecture Tree",
                    expected_start_line=50,
                    expected_end_line=85,
                    key_identifiers=["System Architecture", "backend/app", "frontend/src"],
                )
            ],
            description="Locates system directory layout in README.",
        ),
        BenchmarkQuery(
            query_id="DOC-04",
            category="Documentation Retrieval",
            query_text="Evaluation 1 Implementation Status requirements and completed features",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-DOC-04",
                    file_path="README.md",
                    target_name="Eval 1 Status",
                    expected_start_line=22,
                    expected_end_line=35,
                    key_identifiers=["Evaluation 1 Implementation Status", "Relational Database Storage"],
                )
            ],
            description="Locates Evaluation 1 scope description.",
        ),
        BenchmarkQuery(
            query_id="DOC-05",
            category="Documentation Retrieval",
            query_text="Automated Test Suite 37 automated tests passing pytest",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-DOC-05",
                    file_path="README.md",
                    target_name="Test Suite Doc",
                    expected_start_line=160,
                    expected_end_line=185,
                    key_identifiers=["37 Automated Tests", "test_auth.py", "PASSED"],
                )
            ],
            description="Locates automated test suite documentation.",
        ),
        BenchmarkQuery(
            query_id="DOC-06",
            category="Documentation Retrieval",
            query_text="Team Responsibilities & Deliverables roles backend frontend testing",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-DOC-06",
                    file_path="README.md",
                    target_name="Team Roles Table",
                    expected_start_line=38,
                    expected_end_line=46,
                    key_identifiers=["Team Responsibilities & Deliverables", "Taniya Tandon", "Janvi Aggarwal"],
                )
            ],
            description="Locates team member responsibilities table.",
        ),

        # ====================================================================
        # Category 6: Error Handling & Bug Investigation (6 queries)
        # ====================================================================
        BenchmarkQuery(
            query_id="BUG-01",
            category="Error Handling & Bug Investigation",
            query_text="Session expired Please log in again 401 dispatch repomind_unauthorized",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-BUG-01",
                    file_path="frontend/src/api.ts",
                    target_name="401 Interceptor",
                    expected_start_line=60,
                    expected_end_line=75,
                    key_identifiers=["repomind_unauthorized", "Session expired. Please log in again."],
                )
            ],
            description="Investigates frontend 401 unauthorized session expiry dispatch logic.",
        ),
        BenchmarkQuery(
            query_id="BUG-02",
            category="Error Handling & Bug Investigation",
            query_text="PyJWTError Could not validate credentials 401 unauthorized exception",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-BUG-02",
                    file_path="backend/app/security.py",
                    target_name="Token Decode Error",
                    expected_start_line=35,
                    expected_end_line=49,
                    key_identifiers=["jwt.PyJWTError", "Could not validate credentials"],
                )
            ],
            description="Investigates token decoding exception handling in security service.",
        ),
        BenchmarkQuery(
            query_id="BUG-03",
            category="Error Handling & Bug Investigation",
            query_text="GitHubRateLimitError GitHub API rate limit exceeded x-ratelimit-remaining",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-BUG-03",
                    file_path="backend/app/services/github_client.py",
                    target_name="Rate Limit Error Handling",
                    expected_start_line=38,
                    expected_end_line=55,
                    key_identifiers=["GitHubRateLimitError", "x-ratelimit-remaining"],
                )
            ],
            description="Investigates GitHub rate limit handling in HTTP client.",
        ),
        BenchmarkQuery(
            query_id="BUG-04",
            category="Error Handling & Bug Investigation",
            query_text="HTTPException 409 conflict ingestion job already active for repository",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-BUG-04",
                    file_path="backend/app/routers/repositories.py",
                    target_name="Conflict Ingestion Job",
                    expected_start_line=30,
                    expected_end_line=44,
                    key_identifiers=["HTTP_409_CONFLICT", "already active"],
                )
            ],
            description="Investigates 409 Conflict handling for duplicate/active ingestion jobs.",
        ),
        BenchmarkQuery(
            query_id="BUG-05",
            category="Error Handling & Bug Investigation",
            query_text="class LLMServiceError generation fails across configured providers",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-BUG-05",
                    file_path="backend/app/services/llm_service.py",
                    target_name="LLM Service Error",
                    expected_start_line=15,
                    expected_end_line=27,
                    key_identifiers=["class LLMServiceError(Exception)", "fails across configured providers"],
                )
            ],
            description="Investigates LLM generation service failure exception.",
        ),
        BenchmarkQuery(
            query_id="BUG-06",
            category="Error Handling & Bug Investigation",
            query_text="GitHubNotFoundError Repository not found on GitHub 404",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-BUG-06",
                    file_path="backend/app/services/github_client.py",
                    target_name="GitHub Not Found Error",
                    expected_start_line=38,
                    expected_end_line=42,
                    key_identifiers=["GitHubNotFoundError", "Repository not found on GitHub"],
                )
            ],
            description="Investigates GitHub 404 repository not found error handler.",
        ),

        # ====================================================================
        # Category 7: Cross-File Dependency Investigation (6 queries)
        # ====================================================================
        BenchmarkQuery(
            query_id="DEP-01",
            category="Cross-File Dependency Investigation",
            query_text="get_current_user dependency protecting routes defined in security and used in auth",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-DEP-01-A",
                    file_path="backend/app/security.py",
                    target_name="get_current_user def",
                    expected_start_line=50,
                    expected_end_line=70,
                    key_identifiers=["def get_current_user", "oauth2_scheme"],
                ),
                GroundTruthTarget(
                    target_id="T-DEP-01-B",
                    file_path="backend/app/routers/auth.py",
                    target_name="get_current_user use",
                    expected_start_line=57,
                    expected_end_line=59,
                    key_identifiers=["current_user: User = Depends(get_current_user)"],
                ),
            ],
            description="Investigates route security dependency across security.py and auth.py.",
        ),
        BenchmarkQuery(
            query_id="DEP-02",
            category="Cross-File Dependency Investigation",
            query_text="CodeChunk model imported from models.code_chunk and queried in code_indexing_service",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-DEP-02-A",
                    file_path="backend/app/models/code_chunk.py",
                    target_name="CodeChunk model definition",
                    expected_start_line=7,
                    expected_end_line=30,
                    key_identifiers=["class CodeChunk(Base)", "__tablename__ = \"code_chunks\""],
                ),
                GroundTruthTarget(
                    target_id="T-DEP-02-B",
                    file_path="backend/app/services/code_indexing_service.py",
                    target_name="CodeChunk usage in indexing",
                    expected_start_line=150,
                    expected_end_line=185,
                    key_identifiers=["db.query(CodeChunk)", "CodeChunk("],
                ),
            ],
            description="Investigates CodeChunk persistence model queried and instantiated during indexing.",
        ),
        BenchmarkQuery(
            query_id="DEP-03",
            category="Cross-File Dependency Investigation",
            query_text="GitHubClient imported from services.github_client into code_indexing_service",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-DEP-03-A",
                    file_path="backend/app/services/github_client.py",
                    target_name="GitHubClient class",
                    expected_start_line=26,
                    expected_end_line=45,
                    key_identifiers=["class GitHubClient", "BASE_URL = \"https://api.github.com\""],
                ),
                GroundTruthTarget(
                    target_id="T-DEP-03-B",
                    file_path="backend/app/services/code_indexing_service.py",
                    target_name="GitHubClient initialization in indexing",
                    expected_start_line=40,
                    expected_end_line=55,
                    key_identifiers=["self.github_client = github_client or GitHubClient()"],
                ),
            ],
            description="Investigates GitHubClient dependency injection into CodeIndexingService.",
        ),
        BenchmarkQuery(
            query_id="DEP-04",
            category="Cross-File Dependency Investigation",
            query_text="API_BASE /api in frontend api.ts connecting to FastAPI backend router prefix",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-DEP-04-A",
                    file_path="frontend/src/api.ts",
                    target_name="API_BASE constant",
                    expected_start_line=20,
                    expected_end_line=25,
                    key_identifiers=["const API_BASE = \"/api\";"],
                ),
                GroundTruthTarget(
                    target_id="T-DEP-04-B",
                    file_path="backend/app/routers/auth.py",
                    target_name="Auth router prefix",
                    expected_start_line=13,
                    expected_end_line=17,
                    key_identifiers=["router = APIRouter(prefix=\"/auth\""],
                ),
            ],
            description="Investigates frontend REST API_BASE constant mapping to backend router prefix.",
        ),
        BenchmarkQuery(
            query_id="DEP-05",
            category="Cross-File Dependency Investigation",
            query_text="CodeIntelligenceService search_code method imported and invoked in search router",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-DEP-05-A",
                    file_path="backend/app/routers/search.py",
                    target_name="code_intel_service instantiation in search router",
                    expected_start_line=23,
                    expected_end_line=26,
                    key_identifiers=["code_intel_service = CodeIntelligenceService()"],
                )
            ],
            description="Investigates CodeIntelligenceService integration within the search router.",
        ),
        BenchmarkQuery(
            query_id="DEP-06",
            category="Cross-File Dependency Investigation",
            query_text="Navbar component interface receiving user and activeRepo props from types",
            has_ground_truth=True,
            targets=[
                GroundTruthTarget(
                    target_id="T-DEP-06-A",
                    file_path="frontend/src/components/Navbar.tsx",
                    target_name="NavbarProps interface",
                    expected_start_line=14,
                    expected_end_line=30,
                    key_identifiers=["interface NavbarProps", "user: User | null", "activeRepo?: Repository | null"],
                )
            ],
            description="Investigates Navbar component prop typing dependencies.",
        ),

        # ====================================================================
        # Negative Control Queries (20 queries) - Completely Absent Concepts
        # ====================================================================
        BenchmarkQuery(
            query_id="NEG-01",
            category="Negative Control",
            query_text="GraphQL mutation resolver and subscription schema for bulk assignee updates",
            has_ground_truth=False,
            targets=[],
            description="GraphQL architecture; genuinely absent (RepoMind uses REST API exclusively).",
            negative_control_reason="RepoMind uses REST APIs with FastAPI; no GraphQL schemas, resolvers, or Apollo/Ariadne libraries exist.",
        ),
        BenchmarkQuery(
            query_id="NEG-02",
            category="Negative Control",
            query_text="Redis cluster Sentinel master-replica replication and sentinel failover failback",
            has_ground_truth=False,
            targets=[],
            description="Redis Sentinel clustering; genuinely absent.",
            negative_control_reason="No Redis client, Sentinel configuration, or distributed caching is implemented in RepoMind.",
        ),
        BenchmarkQuery(
            query_id="NEG-03",
            category="Negative Control",
            query_text="Celery distributed worker tasks with RabbitMQ broker AMQP exchange queue routing",
            has_ground_truth=False,
            targets=[],
            description="Celery/RabbitMQ distributed queue; genuinely absent.",
            negative_control_reason="Background jobs use FastAPI BackgroundTasks in-memory; no Celery or RabbitMQ exists in repo.",
        ),
        BenchmarkQuery(
            query_id="NEG-04",
            category="Negative Control",
            query_text="Kubernetes Helm chart deployment templates values.yaml and ingress-nginx controller",
            has_ground_truth=False,
            targets=[],
            description="Kubernetes Helm manifests; genuinely absent.",
            negative_control_reason="No Helm charts, K8s manifests, or ingress configurations exist in the repository.",
        ),
        BenchmarkQuery(
            query_id="NEG-05",
            category="Negative Control",
            query_text="MongoDB BSON document collection and aggregation pipeline match unwind project",
            has_ground_truth=False,
            targets=[],
            description="MongoDB NoSQL database; genuinely absent.",
            negative_control_reason="RepoMind uses relational SQLite / PostgreSQL with SQLAlchemy; no MongoDB/PyMongo exists.",
        ),
        BenchmarkQuery(
            query_id="NEG-06",
            category="Negative Control",
            query_text="Elasticsearch cluster mapping analyzer inverted index and bool query must filter",
            has_ground_truth=False,
            targets=[],
            description="Elasticsearch indexing; genuinely absent.",
            negative_control_reason="Search uses custom SQLite/Python deterministic embeddings, not Elasticsearch or Lucene.",
        ),
        BenchmarkQuery(
            query_id="NEG-07",
            category="Negative Control",
            query_text="gRPC protocol buffer service definitions and protoc compiler generated stubs",
            has_ground_truth=False,
            targets=[],
            description="gRPC / Protobuf RPC services; genuinely absent.",
            negative_control_reason="All communication uses HTTP REST/JSON; no proto files or gRPC runtime exists.",
        ),
        BenchmarkQuery(
            query_id="NEG-08",
            category="Negative Control",
            query_text="WebSockets real-time bidirectional streaming gateway channel multiplexing",
            has_ground_truth=False,
            targets=[],
            description="WebSocket full-duplex communication; genuinely absent.",
            negative_control_reason="RepoMind uses polling for ingestion status; no WebSocket endpoints or clients are implemented.",
        ),
        BenchmarkQuery(
            query_id="NEG-09",
            category="Negative Control",
            query_text="OAuth2 social sign-in with Google, GitHub, or Twitter SSO passport strategy",
            has_ground_truth=False,
            targets=[],
            description="Social SSO OAuth2 authentication; genuinely absent.",
            negative_control_reason="RepoMind implements local email/password registration with Argon2 and JWT bearer tokens; no social SSO.",
        ),
        BenchmarkQuery(
            query_id="NEG-10",
            category="Negative Control",
            query_text="AWS S3 bucket presigned upload url and boto3 IAM role policy configuration",
            has_ground_truth=False,
            targets=[],
            description="AWS S3 cloud storage; genuinely absent.",
            negative_control_reason="No AWS SDK (boto3) or cloud bucket storage integration exists in the repository.",
        ),
        BenchmarkQuery(
            query_id="NEG-11",
            category="Negative Control",
            query_text="Apache Kafka event stream producer and consumer group partition offset commit",
            has_ground_truth=False,
            targets=[],
            description="Apache Kafka event streaming; genuinely absent.",
            negative_control_reason="No Kafka brokers, topics, or streaming event buses exist in RepoMind.",
        ),
        BenchmarkQuery(
            query_id="NEG-12",
            category="Negative Control",
            query_text="TailwindCSS utility class purge configuration in tailwind.config.js plugins",
            has_ground_truth=False,
            targets=[],
            description="TailwindCSS framework; genuinely absent.",
            negative_control_reason="RepoMind uses vanilla CSS with CSS variables in index.css; TailwindCSS is not installed or configured.",
        ),
        BenchmarkQuery(
            query_id="NEG-13",
            category="Negative Control",
            query_text="Dockerfile multi-stage build caching and docker-compose service mesh networking",
            has_ground_truth=False,
            targets=[],
            description="Docker multi-stage containerization; genuinely absent.",
            negative_control_reason="No Dockerfile or docker-compose.yml files exist in the repository.",
        ),
        BenchmarkQuery(
            query_id="NEG-14",
            category="Negative Control",
            query_text="Django ORM migration files and manage.py makemigrations admin site registrations",
            has_ground_truth=False,
            targets=[],
            description="Django framework; genuinely absent.",
            negative_control_reason="Backend is built on FastAPI and SQLAlchemy; Django framework is not used.",
        ),
        BenchmarkQuery(
            query_id="NEG-15",
            category="Negative Control",
            query_text="Stripe webhook checkout billing subscription invoice payment intent handler",
            has_ground_truth=False,
            targets=[],
            description="Stripe payment integration; genuinely absent.",
            negative_control_reason="RepoMind has no billing, subscription, or payment gateway integration.",
        ),
        BenchmarkQuery(
            query_id="NEG-16",
            category="Negative Control",
            query_text="OpenAPI Swagger OAuth2 authorization code flow with PKCE code_challenge verification",
            has_ground_truth=False,
            targets=[],
            description="OAuth2 PKCE authorization flow; genuinely absent.",
            negative_control_reason="RepoMind uses OAuth2 password bearer flow (`/api/auth/login`), not authorization code with PKCE.",
        ),
        BenchmarkQuery(
            query_id="NEG-17",
            category="Negative Control",
            query_text="Prometheus metrics scraper client exporter and Grafana dashboard alert rules",
            has_ground_truth=False,
            targets=[],
            description="Prometheus / Grafana monitoring; genuinely absent.",
            negative_control_reason="No prometheus_client or Grafana telemetry exporters exist in the project.",
        ),
        BenchmarkQuery(
            query_id="NEG-18",
            category="Negative Control",
            query_text="WebRTC peer-to-peer audio video data channel negotiation and STUN/TURN server",
            has_ground_truth=False,
            targets=[],
            description="WebRTC media streaming; genuinely absent.",
            negative_control_reason="No media streaming, ICE candidates, or WebRTC channels exist in RepoMind.",
        ),
        BenchmarkQuery(
            query_id="NEG-19",
            category="Negative Control",
            query_text="Memcached distributed key-value cache cluster slab allocator eviction policies",
            has_ground_truth=False,
            targets=[],
            description="Memcached distributed memory cache; genuinely absent.",
            negative_control_reason="No Memcached client or slab cache allocation exists in RepoMind.",
        ),
        BenchmarkQuery(
            query_id="NEG-20",
            category="Negative Control",
            query_text="Rust WebAssembly wasm-pack bindings and linear memory buffer importObject",
            has_ground_truth=False,
            targets=[],
            description="Rust WASM compilation; genuinely absent.",
            negative_control_reason="No Rust source code, wasm-bindgen, or WebAssembly artifacts exist in the repository.",
        ),
    ]
