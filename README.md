# RepoMind — Open-Source Project Intelligence & Issue Triage Agent

RepoMind is a developer intelligence platform designed to streamline GitHub repository exploration, semantic code understanding, and automated issue investigation. Combining **FastAPI**, **SQLAlchemy 2.0**, **SQLite FTS5 (with PostgreSQL support)**, and **React 18 + TypeScript + Vite**, RepoMind ingests repository code and issue histories, indexes codebases into a hybrid full-text/vector search index, provides interactive multi-turn AI chat, and executes a 12-node **LangGraph Issue Solver Agent** with strict citation validation and AST-checked patch proposals.

---

## 1. Project Overview & Objectives

Managing and contributing to complex open-source repositories often presents steep cognitive overhead: tracebacks are detached from source code, issue reporters omit critical environment parameters, manual code search is slow, and suggested fixes can hallucinate nonexistent files or functions.

**RepoMind solves these challenges by providing:**
1. **Automated Repository Synchronization**: Asynchronous GitHub REST API ingestion of repositories, issues, labels, and pull requests with duplicate rejection and rate-limit backoff.
2. **Deterministic & Semantic Code Intelligence**: Sub-second full-text and semantic code search using SQLite FTS5 and hybrid dense/sparse scoring without requiring paid vector database infrastructure.
3. **Evidence-Grounded Issue Investigation**: A 12-node LangGraph autonomous agent that analyzes bug reports, retrieves relevant source code chunks, investigates root causes, validates citations against exact source lines, generates architectural solutions, writes unified diff patches, validates syntax via Python AST, and proposes automated pytest regression tests.
4. **Local-First & Multi-Provider AI**: Privacy-focused inference running locally on **Ollama (`llama3.2`)** with zero external API fees, coupled with an automatic fallback to **Google Gemini (`gemini-2.5-flash`)** for high resilience.
5. **Interactive Repository Chat**: Multi-turn conversational interface with sliding-window context budgeting and grounded code citation links.

---

## 2. Key Features

- **GitHub Ingestion Engine**: Background asynchronous task fetching repository metadata and up to 300 issues with duplicate-safe synchronization and rate-limit handling.
- **SQLite FTS5 Full-Text Search**: Fast SQLite virtual table indexing (`code_chunks_fts`) with BM25 ranking, reducing candidate retrieval from multi-second scans to <100ms.
- **Language-Aware Code Chunker**: Syntax-aware splitting (`chunk_size=1000`, `chunk_overlap=150`) with class context propagation, comment association, and metadata tagging.
- **12-Node LangGraph Issue Solver**: Bounded, state-driven workflow orchestrating issue understanding, multi-hop code retrieval, root-cause reasoning, AST patch validation, self-correction, and regression test generation.
- **Strict Citation & Evidence Validation**: Multi-tier snippet matching (exact substring, line-trimmed, whitespace-normalized, token subsequence), integer line-range overlap verification, and cross-repository isolation.
- **Claim-Versus-Fact Separation**: Output schemas enforce strict separation across `reporter_claims`, `repository_facts`, `ai_hypotheses`, and `unknowns`. Unverified claims are prohibited from confirming root causes.
- **Interactive AI Chat Explorer**: Multi-turn conversation sessions with repository scoping, message persistence, bounded token windows, and grounded file citations.
- **Dual-Engine LangGraph Architecture**: Executes seamlessly on the official `langgraph.graph.StateGraph` engine, with a zero-dependency pure-Python asynchronous state machine fallback when the library is not installed.
- **Strict Security & Authentication**: Argon2id password hashing via `pwdlib`, 30-minute JWT bearer token authorization, high-entropy dynamic secrets, and origin-whitelisted CORS protection.

---

## 3. Technology Stack

| Layer | Technologies | Rationale |
| :--- | :--- | :--- |
| **Backend Framework** | Python 3.12+ / 3.14, FastAPI, Pydantic v2 | High-performance async REST API, strict request/response data contracts, and automatic OpenAPI schema generation. |
| **Agent Orchestration** | LangGraph, LangChain Core | State machine workflow management with conditional loops, bounded retries, and pure-Python runtime fallback. |
| **Primary LLM** | Ollama (`llama3.2`) | Local, private, zero-cost inference running on developer hardware via HTTP REST API (`http://localhost:11434`). |
| **Fallback LLM** | Google Gemini (`gemini-2.5-flash`) | Transparent cloud fallback invoked only if local Ollama encounters a recoverable failure. |
| **Database & Search** | SQLAlchemy 2.0, SQLite FTS5, PostgreSQL 16+ | Dual-compatible relational ORM with native SQLite FTS5 virtual tables for BM25 search; optional PostgreSQL JSONB support. |
| **Security & Auth** | Argon2id (`pwdlib`, `argon2-cffi`), PyJWT, OAuth2 | Modern cryptographic password hashing, stateless JWT authorization, and strict origin validation. |
| **Frontend SPA** | React 18, TypeScript, Vite, TailwindCSS | Fast single-page application with dark theme, responsive sidebar navigation, and Lucide React iconography. |
| **Testing** | pytest, pytest-asyncio, Starlette TestClient | 338 automated unit, integration, and regression tests across services, routers, agents, and security. |

---

## 4. System Architecture

```
RepoMind/
├── backend/
│   ├── app/
│   │   ├── config.py                  # Pydantic Settings reading .env with secrets validation
│   │   ├── database.py                # SQLAlchemy 2.0 engine, SQLite foreign keys & get_db
│   │   ├── security.py                # Argon2id password hashing & JWT bearer token auth
│   │   ├── main.py                    # FastAPI application, CORS middleware & router mounts
│   │   ├── agents/
│   │   │   └── issue_solver/          # LangGraph Issue Solver Agent
│   │   │       ├── graph.py           # StateGraph builder, conditional routers & fallback engine
│   │   │       ├── nodes.py           # 12 Node implementations & strict evidence validation
│   │   │       ├── state.py           # IssueSolverState TypedDict definition
│   │   │       ├── schemas.py         # Pydantic models for graph inputs and node outputs
│   │   │       ├── prompts.py         # Structured LangChain prompt templates
│   │   │       └── patch_validator.py # In-memory unified diff & Python AST parser
│   │   ├── models/                    # SQLAlchemy ORM Models
│   │   │   ├── user.py                # users table
│   │   │   ├── repository.py          # repositories table
│   │   │   ├── issue.py               # issues table (labels stored as JSON / JSONB)
│   │   │   ├── pull_request.py        # pull_requests table
│   │   │   ├── ingestion_job.py       # ingestion_jobs background status tracking
│   │   │   ├── code_chunk.py          # code_chunks table & code_chunks_fts virtual table
│   │   │   ├── code_index_status.py   # code_index_statuses table
│   │   │   ├── issue_analysis.py      # issue_analyses diagnosis results
│   │   │   ├── action_recommendation.py # action_recommendations actionable steps
│   │   │   └── conversation.py        # conversations & chat_messages tables
│   │   ├── routers/                   # REST API Endpoints under /api
│   │   │   ├── auth.py                # /api/auth (register, login, me)
│   │   │   ├── repositories.py        # /api/repositories (CRUD, sync, index-code)
│   │   │   ├── issues.py              # /api/issues (list, filters, details, duplicates, draft-reply)
│   │   │   ├── analysis.py            # /api/issues/{id}/diagnose (LangGraph solver trigger)
│   │   │   ├── conversations.py       # /api/conversations (chat sessions & messaging)
│   │   │   ├── jobs.py                # /api/jobs/{id} (ingestion status polling)
│   │   │   ├── search.py              # /api/search/explain (semantic code explanation)
│   │   │   └── pull_requests.py       # /api/pull-requests
│   │   ├── schemas/                   # Pydantic Request/Response DTOs
│   │   └── services/                  # Core Business Logic
│   │       ├── triage_service.py      # Facade coordinating LangGraph solver execution
│   │       ├── rag_service.py         # FTS5 retrieval, BM25 scoring & deduplication
│   │       ├── code_indexing_service.py # Repository file walk & chunk persistence
│   │       ├── code_chunker.py        # Language-routed AST & recursive chunking
│   │       ├── embedding_service.py   # Local hybrid & deterministic embeddings
│   │       ├── llm_service.py         # Ollama client with automatic Gemini fallback
│   │       ├── conversation_service.py# Multi-turn chat context & persistence
│   │       └── github_client.py       # HTTPX client for GitHub REST API
│   ├── tests/                         # Automated Test Suite (338 tests)
│   ├── pytest.ini                     # Pytest configuration
│   └── requirements.txt               # Backend Python dependencies
├── frontend/
│   ├── src/
│   │   ├── api.ts                     # Typed API client with auto Authorization headers
│   │   ├── types.ts                   # TypeScript interfaces matching backend schemas
│   │   ├── components/
│   │   │   ├── Navbar.tsx             # Brand header, auth status & modal triggers
│   │   │   ├── Sidebar.tsx            # View switcher (Repositories, Issues, Pulls, Chat)
│   │   │   ├── RepositoryList.tsx     # Repository cards with add, sync, delete actions
│   │   │   ├── AddRepositoryModal.tsx # URL input & live ingestion progress polling
│   │   │   ├── IssueExplorer.tsx      # Multi-parameter filter toolbar & paginated issues
│   │   │   ├── IssueDetailModal.tsx   # Issue details, markdown view & AI diagnosis trigger
│   │   │   ├── ChatExplorer.tsx       # Interactive AI chat with code citations
│   │   │   └── AuthModal.tsx          # Login & registration dialog
│   │   ├── App.tsx                    # Main layout container & state coordinator
│   │   └── main.tsx                   # React root entry point
│   ├── package.json                   # Frontend dependencies
│   └── vite.config.ts                 # Vite bundler configuration
├── scripts/                           # Database inspection & verification scripts
├── start_app.ps1                      # Windows PowerShell one-click launcher
├── start_app.bat                      # Windows Batch one-click launcher
├── run_backend.py                     # Standalone Uvicorn launcher
├── create_tables.py                   # Relational database table creator
├── .env.example                       # Safe environment template with placeholders
└── README.md
```

---

## 5. RAG Pipeline & Repository Indexing

RepoMind incorporates a multi-tier code retrieval architecture designed for high precision without the operational complexity or cost of an external vector database.

```mermaid
flowchart LR
    SRC["Repository Source Code"] --> CHUNK["Code Chunker\n(AST & Recursive Splitting)"]
    CHUNK --> SQL["SQLite code_chunks\n(Relational Metadata)"]
    CHUNK --> FTS["SQLite code_chunks_fts\n(FTS5 Virtual Table)"]
    
    QUERY["Investigation Query"] --> RETRIEVE["RAGService.retrieve_evidence()"]
    FTS -->|FTS5 BM25 Scan <100ms| RETRIEVE
    SQL -->|File Path & Line Metadata| RETRIEVE
    RETRIEVE --> RANK["Hybrid Relevance Scoring\n(BM25 + Dense Hash + Keyword Bonus)"]
    RANK --> DEDUP["deduplicate_evidence_chunks()\n(Cap at 8 Chunks / 12KB Budget)"]
    DEDUP --> AGENT["LangGraph Solver State"]
```

1. **Syntax-Aware Chunking**:
   - `CodeChunker` segments files using syntax-aware boundaries for Python, JavaScript, TypeScript, and Markdown.
   - Attaches start/end line numbers, file paths, repository scoping, chunk hashes, and language tags.
2. **SQLite FTS5 Full-Text Indexing**:
   - Chunks are synced into the `code_chunks_fts` virtual table using the SQLite `unicode61` tokenizer.
   - Fast full-text candidate selection executes in **<100ms**, replacing slow unindexed SQL `ILIKE` scans.
3. **Hybrid Relevance Scoring**:
   - Combines FTS5 BM25 rank, 128-dimensional deterministic semantic embedding cosine similarity, and exact file-path matching bonuses.
4. **Bounded Context Budgeting**:
   - `_format_evidence_context()` caps each chunk at 2,000 characters (60 lines) and bounds total prompt evidence to 12,000 characters to prevent context window dilution in local LLMs.

---

## 6. Interactive AI Chat Functionality

RepoMind includes a dedicated, persistent conversational assistant (`ChatExplorer.tsx`):
- **Repository-Scoped Conversations**: Discussions are strictly scoped to a selected repository and user (`POST /api/conversations`).
- **Grounded Source Citations**: When explaining repository logic, the assistant cites exact files and line ranges from the indexed RAG pipeline.
- **Bounded Sliding-Window Context**: The server (`ConversationService`) clamps message history to the most recent turns to maintain high inference speed while retaining ongoing conversation context.
- **Full Session Management**: Supports listing conversations with last-message previews, renaming session titles, and cascading deletion.

---

## 7. LangGraph Issue-Solving Workflow

When an engineer triggers **Diagnose** on an issue (`POST /api/issues/{id}/diagnose`), RepoMind delegates execution to `solve_issue_graph()`:

```mermaid
flowchart TD
    START(["Start"]) --> N1["Node 1: understand_issue\n(Semantic extraction: errors, symbols, traces)"]
    N1 --> N2["Node 2: initial_retrieval\n(FTS5 Candidate Selection + Hybrid Scoring)"]
    N2 --> N3["Node 3: analyze_evidence\n(Sufficiency & callee dependency check)"]
    
    N3 --> ROUTE_HOP{"route_after_evidence_analysis\n(Hop < 3 & Next Queries Exist?)"}
    ROUTE_HOP -- "Insufficient" --> N4["Node 4: multi_hop_retrieval\n(Bounded 2nd/3rd hop for callees)"]
    N4 --> N3
    ROUTE_HOP -- "Sufficient or Max Hops" --> N5["Node 5: investigate_root_cause\n(Causal failure mechanism & citations)"]
    
    N5 --> N6["Node 6: validate_evidence\n(Strict line-range & 4-tier snippet verification)"]
    N6 --> N7["Node 7: generate_solution\n(Architectural remediation plan & steps)"]
    N7 --> N8["Node 8: generate_patch\n(Target file verification & unified diff)"]
    N8 --> N9["Node 9: validate_patch\n(Non-destructive Python AST & hunk parsing)"]
    
    N9 --> ROUTE_PATCH{"route_after_patch_validation\n(Invalid Patch & Retries < 2?)"}
    ROUTE_PATCH -- "Syntax Error" --> N10["Node 10: correct_patch\n(Self-correction with AST error feedback)"]
    N10 --> N9
    ROUTE_PATCH -- "Valid or Max Retries" --> N11["Node 11: generate_tests\n(Automated pytest regression generation)"]
    
    N11 --> N12["Node 12: finalize_output\n(4-way fact/claim separation & DB persistence)"]
    N12 --> END(["End: HTTP 200 IssueAnalysisResponse"])
```

### The 12 Implemented Graph Nodes:
1. `understand_issue`: Extracts problem summaries, stack traces, reproduction steps, technical terms, and candidate files without truncation.
2. `initial_retrieval`: Queries `RAGService` with extracted terms and error symbols for top candidate chunks.
3. `analyze_evidence`: Evaluates coverage of the failing code path and suggests callee queries for second-hop expansion.
4. `multi_hop_retrieval`: Executes a bounded second or third retrieval hop; deduplicates chunks up to a hard cap of 8.
5. `investigate_root_cause`: Conducts grounded LLM causal analysis, priority rating (`P0_CRITICAL` through `P3_LOW`), category classification, and code citations.
6. `validate_evidence`: Strict multi-tier verification:
   - Path normalization and repository scoping (`repository_id == target_repo_id`).
   - Line number validation (`start_line <= end_line`, positive integers).
   - Chunk line boundary overlap (`max(start, cs) <= min(end, ce)`).
   - 4-tier snippet matching: exact substring $\to$ line-trimmed $\to$ whitespace-collapsed $\to$ quote-normalized token subsequence.
   - Claim grounding: any ungrounded citation forces `is_confirmed = False`.
7. `generate_solution`: Generates architectural remediation steps and potential side-effects.
8. `generate_patch`: If the target file is verified in repository chunks, generates a unified diff patch; otherwise safely suppresses generation (`can_safely_patch = False`).
9. `validate_patch`: In-memory AST validation (`ast.parse`) checking diff headers, hunk line counts, and Python syntax.
10. `correct_patch`: Feeds syntax and AST parser error messages back to the LLM for bounded self-correction (up to 2 retries).
11. `generate_tests`: Proposes targeted pytest regression tests reproducing the defect (`was_executed = False`).
12. `finalize_output`: Persists `IssueAnalysis` and `ActionRecommendation` records; populates the 4-way evidence breakdown (`reporter_claims`, `repository_facts`, `ai_hypotheses`, `unknowns`).

---

## 8. Ollama Local LLM Configuration

RepoMind uses **Ollama** as its primary inference engine to guarantee zero API cost and private local execution.

1. **Install Ollama**: Download from [https://ollama.com](https://ollama.com).
2. **Start Ollama Service**:
   ```powershell
   ollama serve
   ```
3. **Pull Default Model**:
   ```powershell
   ollama pull llama3.2
   ```
4. **Configuration in `.env`**:
   ```env
   LLM_PRIMARY_PROVIDER=ollama
   OLLAMA_BASE_URL=http://localhost:11434
   OLLAMA_MODEL=llama3.2
   LLM_TIMEOUT_SECONDS=60
   LLM_MAX_RETRIES=1
   ```

---

## 9. Google Gemini Fallback Configuration

If the local Ollama daemon is offline, unresponsive, or encounters a recoverable error, RepoMind can transparently fall back to Google Gemini:

1. **Obtain API Key**: Get a Google AI Studio key from [https://aistudio.google.com/](https://aistudio.google.com/).
2. **Configure `.env`**:
   ```env
   LLM_FALLBACK_PROVIDER=gemini
   LLM_EXTERNAL_FALLBACK_ENABLED=true
   GEMINI_API_KEY=your_actual_gemini_api_key
   GEMINI_MODEL=gemini-2.5-flash
   ```
3. **Fallback Behavior**:
   - If `GEMINI_API_KEY` is not set or `LLM_EXTERNAL_FALLBACK_ENABLED=false`, external fallback is disabled and the system operates in strict local mode.
   - When enabled, `LLMService` captures Ollama connection errors and automatically routes the request to Gemini 2.5 Flash without crashing the investigation workflow.

---

## 10. Backend & Frontend Setup

### Prerequisites
- **Python**: 3.12, 3.13, or 3.14
- **Node.js**: v18+ (tested on Node v20/v24 and npm 10/11)
- **Git**

### 1. Clone Repository & Setup Virtual Environment
```bash
git clone https://github.com/TaniyaTandon/RepoMind.git
cd RepoMind
python -m venv venv

# Windows PowerShell:
.\venv\Scripts\Activate.ps1

# Linux / macOS:
source venv/bin/activate
```

### 2. Install Backend Dependencies
```bash
pip install -r backend/requirements.txt
```

### 3. Install Frontend Dependencies
```bash
cd frontend
npm install
cd ..
```

---

## 11. Environment-Variable Configuration

Copy `.env.example` to create your active `.env` file:
```powershell
Copy-Item .env.example .env
```

### Key Configuration Variables:
```env
# Database
DATABASE_URL=sqlite:///./repomind.db

# Authentication (48-char random secret generated automatically if omitted)
JWT_SECRET_KEY=replace-with-a-random-secret
JWT_ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=30

# Optional: GitHub personal access token for higher rate limits (5,000 req/hr)
GITHUB_TOKEN=

# Primary Local LLM
LLM_PRIMARY_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2

# Fallback Cloud LLM
LLM_FALLBACK_PROVIDER=gemini
LLM_EXTERNAL_FALLBACK_ENABLED=true
GEMINI_API_KEY=
GEMINI_MODEL=gemini-2.5-flash

# Embeddings & RAG
EMBEDDING_PROVIDER=local
EMBEDDING_MODEL=all-MiniLM-L6-v2
CHUNK_SIZE=1000
CHUNK_OVERLAP=150
RAG_TOP_K=5
RAG_SIMILARITY_THRESHOLD=0.20
```

> [!IMPORTANT]
> `.env` is explicitly ignored by Git (`.gitignore`). Never commit real credentials, GitHub tokens, or Gemini API keys.

---

## 12. Database Setup

RepoMind defaults to SQLite (`repomind.db`) in write-ahead logging (WAL) mode with foreign keys enabled.

### Initialize Tables:
```powershell
python create_tables.py
```
This initializes all relational tables (`users`, `repositories`, `issues`, `pull_requests`, `ingestion_jobs`, `code_chunks`, `code_index_statuses`, `issue_analyses`, `action_recommendations`, `conversations`, `chat_messages`) and the FTS5 full-text search virtual table (`code_chunks_fts`).

### Optional PostgreSQL Setup:
Set `DATABASE_URL` in `.env`:
```env
DATABASE_URL=postgresql+psycopg://user:password@localhost:5432/repomind
```

---

## 13. Application Startup Commands

### One-Click Startup (Windows)
To concurrently launch both the FastAPI backend and Vite frontend development server:

```powershell
# Using PowerShell:
.\start_app.ps1

# Using Command Prompt:
start_app.bat
```

### Manual Service Startup

#### 1. Start FastAPI Backend:
```powershell
$env:PYTHONPATH="backend"
python run_backend.py
```
*Alternative via Uvicorn:*
```powershell
uvicorn app.main:app --app-dir backend --reload --port 8000
```
- **Backend API**: [http://localhost:8000](http://localhost:8000)
- **Interactive Swagger Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **Alternative ReDoc**: [http://localhost:8000/redoc](http://localhost:8000/redoc)

#### 2. Start Vite Frontend:
```powershell
cd frontend
npm run dev
```
- **Frontend Dashboard**: [http://localhost:5173](http://localhost:5173)

---

## 14. Testing Instructions & Verified Results

RepoMind includes a comprehensive test suite of **338 automated tests** covering security, token validation, AST diff analysis, multi-hop RAG, evidence grounding, and issue triage.

### Running Test Suites

Always specify `PYTHONPATH="backend"` when invoking pytest:

```powershell
# Set Python path (PowerShell):
$env:PYTHONPATH="backend"

# Run Core Regression Suites (112 tests):
pytest backend/tests/test_cors.py backend/tests/test_auth.py backend/tests/test_security.py backend/tests/test_phase2_5_8d_2b_evidence_validation.py backend/tests/test_phase212_langgraph_solver.py backend/tests/test_triage.py backend/tests/test_triage_stage4.py -v

# Run Complete Repository Test Suite (338 tests):
pytest backend/tests/ -v
```

### Verified Test Suite Breakdown (112 Core Tests):
- **CORS Protection** (`test_cors.py`): **3/3 PASSED** (origin whitelisting, preflight handling, rejection of untrusted origins)
- **Authentication & User Management** (`test_auth.py`): **9/9 PASSED** (Argon2 registration, login tokens, credentials validation)
- **Cryptographic Security** (`test_security.py`): **4/4 PASSED** (JWT expiration, decoding, user status checks)
- **Strict Citation Validation** (`test_phase2_5_8d_2b_evidence_validation.py`): **12/12 PASSED** (line-range boundaries, chunk overlap, 4-tier snippet matching, fact/hypothesis isolation)
- **LangGraph Solver State Machine** (`test_phase212_langgraph_solver.py`): **15/15 PASSED** (end-to-end graph execution, multi-hop routing, patch validation, fallback engine)
- **Issue Triage & Diagnostics** (`test_triage.py`, `test_triage_stage4.py`): **69/69 PASSED** (feature extraction, category classification, priority evaluation)

```
============================= 112 passed in 4.76s =============================
```

---

## 15. Current Implementation Limitations

To maintain architectural transparency, the following technical boundaries are explicitly documented:

1. **AST Validation Language Scope**: Patch AST syntax validation (`validate_patch_node`) uses Python's built-in `ast.parse()`. For non-Python languages (JavaScript, TypeScript, Go), the validator enforces unified diff hunk header structure and patch syntax, but does not perform full language-specific AST compilation.
2. **Suggested Test Execution Environment**: Automated pytest code generated in Node 11 (`generate_tests_node`) is proposed test code with `was_executed = False`. Suggested tests are not executed against a live sandboxed Docker container.
3. **Sequential LLM Inference Latency**: When running entirely on local CPU hardware via Ollama `llama3.2`, sequential execution of the 6 core investigation nodes requires ~18–30s per inference turn, yielding a total pipeline latency of ~138s (~2.3 minutes) per deep issue investigation.
4. **Chunk Boundary Limits**: Bugs spanning more lines than a retrieved chunk (max 60 lines per chunk) require multi-hop retrieval or full-file context expansion. RepoMind strictly refuses to guess or cite lines outside verified chunks.
