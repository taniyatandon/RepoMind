export interface User {
  id: number;
  email: string;
  username: string | null;
  is_active: boolean;
  created_at: string;
}

export interface AuthResponse {
  access_token: string;
  token_type: string;
  user: User;
}

export interface Repository {
  id: number;
  github_repo_id: number;
  full_name: string;
  name: string;
  owner: string;
  description: string | null;
  html_url: string;
  language: string | null;
  stargazers_count: number;
  forks_count: number;
  open_issues_count: number;
  last_synced_at: string | null;
  created_at: string;
  stored_issues_count?: number;
  stored_open_issues_count?: number;
  stored_closed_issues_count?: number;
  stored_prs_count?: number;
  stored_open_prs_count?: number;
  stored_merged_prs_count?: number;
  stored_closed_prs_count?: number;
  indexing_status?: string | null;
  indexed_chunks?: number;
  indexing_total_files?: number;
  indexing_error?: string | null;
  last_indexed_at?: string | null;
}

export interface IssueLabel {
  name: string;
  color?: string;
  description?: string;
}

export interface Issue {
  id: number;
  repository_id: number;
  github_issue_id: number;
  issue_number: number;
  title: string;
  body: string | null;
  state: "open" | "closed" | string;
  author: string | null;
  labels: (IssueLabel | string)[];
  comments_count: number;
  html_url: string;
  created_at: string;
  updated_at: string;
  closed_at: string | null;
  provenance?: string;
}

export interface PaginatedIssues {
  items: Issue[];
  total: number;
  page: number;
  per_page: number;
  total_pages: number;
  total_open?: number;
  total_closed?: number;
}

export interface PullRequest {
  id: number;
  repository_id: number;
  github_pr_id: number;
  pr_number: number;
  title: string;
  body: string | null;
  state: "open" | "closed" | "merged" | string;
  is_merged: boolean;
  merged_at: string | null;
  author: string | null;
  labels: (IssueLabel | string)[];
  html_url: string;
  diff_url: string | null;
  created_at: string;
  updated_at: string;
  closed_at: string | null;
}

export interface PaginatedPullRequests {
  items: PullRequest[];
  total: number;
  page: number;
  per_page: number;
  total_pages: number;
}

export interface PullRequestFinding {
  severity: "critical" | "high" | "medium" | "low" | "info" | string;
  category: string;
  title: string;
  explanation: string;
  recommendation?: string | null;
  file_path: string;
  line_start?: number | null;
  line_end?: number | null;
  side?: "after" | "before" | null;
  code_quote?: string | null;
  evidence_basis?: string | null;
  verified_anchor: boolean;
}

export interface PullRequestSuggestion {
  severity: string;
  category: string;
  title: string;
  explanation: string;
  recommendation?: string | null;
  file_path?: string | null;
  line_start?: number | null;
  line_end?: number | null;
  side?: "after" | "before" | null;
  code_quote?: string | null;
  verified_anchor: boolean;
}

export interface PullRequestCoverage {
  total_files: number;
  total_commits: number;
  analyzed_files: string[];
  partial_files: string[];
  skipped_files: string[];
  binary_or_unavailable_files: string[];
  deleted_files: string[];
  is_partial_coverage: boolean;
  batches_executed: number;
  coverage_note?: string | null;
}

export interface PullRequestAnalysis {
  id: number;
  pull_request_id: number;
  status: string;
  error_message?: string | null;
  model_version: string;
  diff_content_digest?: string | null;
  trace_id?: string | null;
  llm_provider?: string | null;
  llm_model?: string | null;
  provider_failover: boolean;
  fallback_used: boolean;
  execution_status?: string | null;
  cached: boolean;
  summary?: string | null;
  risk_level: "critical" | "high" | "medium" | "low" | string;
  risk_rationale?: string | null;
  changed_components: string[];
  findings: PullRequestFinding[];
  suggestions: PullRequestSuggestion[];
  coverage: PullRequestCoverage;
  repository_context: Array<{
    file_path?: string;
    start_line?: number;
    end_line?: number;
    source_url?: string;
  }>;
  unknowns: string[];
  analyzed_at?: string | null;
}

export interface PullRequestAnalysisJobStatus {
  pull_request_id: number;
  status: "idle" | "pending" | "running" | "completed" | "failed" | string;
  message?: string | null;
  error_message?: string | null;
  started_at?: string | null;
  completed_at?: string | null;
  analyzed_at?: string | null;
}

export interface IngestionJob {
  id: number;
  repository_id: number | null;
  repository_name: string;
  status: "pending" | "running" | "completed" | "failed";
  total_issues_ingested: number;
  started_at: string;
  completed_at: string | null;
  error_message: string | null;
}

export interface IngestAcceptedResponse {
  message: string;
  job_id: number;
  status: string;
  repository_name: string;
}

export interface ActionRecommendation {
  id: number;
  issue_id: number;
  action_type: string;
  action_title: string;
  rationale: string;
  severity: "critical" | "warning" | "info" | string;
  created_at: string;
}

export interface IssueAnalysis {
  id: number;
  issue_id: number;
  category: "bug" | "feature_request" | "improvement" | "question" | "documentation" | string;
  priority: "P0_CRITICAL" | "P1_HIGH" | "P2_MEDIUM" | "P3_LOW" | string;
  confidence: number;
  model_version: string;
  triage_source?: "ai_langgraph" | "partial_fallback" | "deterministic_fallback" | string;
  field_provenance?: Record<string, string>;
  llm_provider?: string;
  llm_model?: string;
  provider_failover?: boolean;
  fallback_used?: boolean;
  execution_status?: string | null;
  trace_id?: string | null;
  provider_info?: {
    trace_id?: string | null;
    summary?: {
      execution_status?: string;
      llm_provider?: string | null;
      llm_model?: string | null;
      providers_used?: string[];
      provider_failover?: boolean;
      fallback_used?: boolean;
      artifact_providers?: Record<
        string,
        {
          provider?: string | null;
          model?: string | null;
          provider_failover?: boolean;
          fallback_used?: boolean;
        } | null
      >;
    };
    steps?: Record<
      string,
      {
        status?: string;
        provider?: string | null;
        model?: string | null;
        provider_failover?: boolean;
        fallback_used?: boolean;
      }
    >;
  } | null;
  root_cause_hypothesis: string | null;
  error_type: string | null;
  stack_trace_detected: boolean;
  reproduction_steps_detected: boolean;
  extracted_stack_trace: string | null;
  affected_components: string[];
  issue_facts: { kind: string; label: string; value: string; url?: string }[];
  repository_evidence: {
    file_path: string;
    start_line: number;
    end_line: number;
    matched_terms: string[];
    snippet: string;
    commit_sha: string | null;
  }[];
  assumptions: string[];
  priority_rationale: string | null;
  repository_index_status: string | null;
  repository_indexed_at: string | null;
  fix_target_file: string | null;
  proposed_code_patch: string | null;
  verification_test_code: string | null;
  patch_explanation: string | null;
  solution_summary?: string | null;
  implementation_steps?: string[];
  reporter_claims?: { kind: string; label: string; value: string; url?: string }[];
  repository_facts?: {
    citation: string;
    file_path: string;
    lines: string;
    snippet: string;
    matched_terms: string[];
    commit_sha?: string | null;
  }[];
  ai_hypotheses?: string[];
  unknowns?: string[];
  analyzed_at: string;
  recommendations: ActionRecommendation[];
}

export interface Commit {
  id: number;
  repository_id: number;
  pull_request_id: number | null;
  sha: string;
  message: string;
  author_name: string | null;
  author_email: string | null;
  committed_at: string | null;
  html_url: string | null;
  created_at: string;
}

export interface CodeDiff {
  id: number;
  repository_id: number;
  pull_request_id: number;
  commit_sha: string | null;
  filename: string;
  previous_filename: string | null;
  status: "added" | "modified" | "removed" | "renamed" | string;
  additions: number;
  deletions: number;
  changes_count: number;
  diff_content: string | null;
  raw_url: string | null;
  created_at: string;
}

export interface ResolvedIssueSummary {
  id: number;
  issue_number: number;
  title: string;
  state: string;
  html_url: string;
}

export interface PullRequestChanges {
  pr_id: number;
  pr_number: number;
  total_commits: number;
  total_files_changed: number;
  total_additions: number;
  total_deletions: number;
  diff_sync_status?: "complete" | "partial" | "stale" | "failed" | string | null;
  diffs_synced_at?: string | null;
  diff_sync_error?: string | null;
  resolved_issues: ResolvedIssueSummary[];
  commits: Commit[];
  files: CodeDiff[];
}

// Global Search & Command Palette (Phase 1)
export interface SearchResultRepository {
  id: number;
  type: "repository";
  name: string;
  owner: string;
  full_name: string;
  description: string | null;
  language: string | null;
  stargazers_count: number;
  open_issues_count: number;
}

export interface SearchResultIssue {
  id: number;
  type: "issue";
  repository_id: number;
  repository_name: string;
  issue_number: number;
  title: string;
  state: string;
  comments_count: number;
  labels: (IssueLabel | string | { name: string; color?: string })[];
}

export interface SearchResultPullRequest {
  id: number;
  type: "pull_request";
  repository_id: number;
  repository_name: string;
  pr_number: number;
  title: string;
  state: string;
  is_merged: boolean;
  author: string | null;
  created_at: string | null;
}

// Phase 2: Semantic Code Search & AI Intelligence
export interface SearchResultCodeChunk {
  id: number;
  type: "code_chunk";
  repository_id: number;
  repository_name: string;
  file_path: string;
  language: string;
  start_line: number;
  end_line: number;
  content: string;
  relevance_score: number;
}

export interface SearchResultInvestigation {
  id: number;
  type: "investigation";
  issue_id: number;
  issue_number: number;
  issue_title: string;
  repository_id: number;
  repository_name: string;
  priority: string | null;
  error_type: string;
  root_cause_hypothesis: string;
  fix_target_file: string | null;
  confidence: number | null;
  analyzed_at: string | null;
}

export interface CodeCitation {
  file_path: string;
  start_line: number;
  end_line: number;
  snippet: string;
  relevance: number;
}

export interface ChatCodeCitation {
  id?: number | null;
  file_path: string;
  start_line: number;
  end_line: number;
  language?: string;
  repository_name?: string | null;
  snippet: string;
  relevance?: number;
  relevance_score?: number;
  matched_aspects?: string[];
}

export interface AIExplanationResponse {
  query: string;
  answer: string;
  evidence_sufficient: boolean;
  citations: CodeCitation[];
  retrieved_chunks_count: number;
}

export interface CodeIndexStatus {
  repository_id: number;
  status: "not_indexed" | "indexing" | "indexed" | "partially_indexed" | "failed" | "ready" | string;
  total_files: number;
  indexed_chunks: number;
  commit_sha?: string | null;
  last_indexed_at: string | null;
  error_message: string | null;
}

export type SearchMode = "all" | "code" | "investigations" | "keyword";

export interface GlobalSearchResponse {
  query: string;
  mode?: SearchMode | string;
  total: number;
  repositories: SearchResultRepository[];
  issues: SearchResultIssue[];
  pull_requests: SearchResultPullRequest[];
  code_chunks?: SearchResultCodeChunk[];
  investigations?: SearchResultInvestigation[];
}

export type ChatResponseMode =
  | "general_ai"
  | "ai_answer"
  | "hybrid_answer"
  | "retrieval_only"
  | "insufficient_evidence"
  | "provider_unavailable"
  | "partial_answer"
  | "contradictory_evidence";

export interface ChatMessage {
  id: number;
  conversation_id: number;
  role: "user" | "assistant";
  content: string;
  message_metadata?: {
    citations?: ChatCodeCitation[];
    evidence_sufficient?: boolean;
    is_error?: boolean;
    response_mode?: ChatResponseMode | string;
    evidence_status?: string;
    question_category?: string;
    missing_aspects?: string[];
    contradictions?: string[];
    provider_used?: string | null;
    model_used?: string | null;
    provider_failover?: boolean;
    fallback_used?: boolean;
    unverified_references?: string[];
    repository_id?: number | null;
    repository_name?: string | null;
  } | null;
  created_at: string;
}

export interface ConversationSummary {
  id: number;
  user_id: number;
  repository_id: number | null;
  repository_name: string | null;
  title: string;
  created_at: string;
  updated_at: string;
  message_count: number;
  last_message_preview: string | null;
}

export interface ConversationDetail {
  id: number;
  user_id: number;
  repository_id: number | null;
  repository_name: string | null;
  title: string;
  created_at: string;
  updated_at: string;
  messages: ChatMessage[];
}

export interface ConversationListResponse {
  items: ConversationSummary[];
  total: number;
  limit: number;
  offset: number;
}

// Phase 3: Repository Architecture Intelligence
export type DiagramType =
  | "system_architecture"
  | "application_flowchart"
  | "api_architecture"
  | "sequence"
  | "database_er"
  | "class_diagram"
  | "module_dependency"
  | "data_flow"
  | "deployment_architecture"
  | "state_diagram";

export interface ArchitectureSnapshot {
  id: number;
  repository_id: number;
  version: number;
  status: string;
  commit_sha: string | null;
  commit_message: string | null;
  files_analyzed: number;
  files_unparsed: number;
  unparsed_files: string[];
  languages_detected: string[];
  coverage_summary: Record<string, any>;
  summary: string | null;
  error_message: string | null;
  created_at: string;
  completed_at: string | null;
  progress_stage?: string | null;
  progress_message?: string | null;
  files_total?: number | null;
  cache_hits?: number | null;
  files_to_download?: number | null;
}

export interface ArchitectureNode {
  id: number;
  snapshot_id: number;
  repository_id: number;
  stable_id: string;
  mermaid_id: string;
  node_type: string;
  name: string;
  module: string | null;
  file_path: string | null;
  start_line: number | null;
  end_line: number | null;
  language: string | null;
  description: string | null;
  responsibility: string | null;
  signature: string | null;
  extraction_method: string;
  verification_status: string;
  confidence: number;
  attributes: Record<string, any>;
}

export interface ArchitectureEdge {
  id: number;
  snapshot_id: number;
  repository_id: number;
  stable_id: string;
  source_node_id: string;
  target_node_id: string;
  edge_type: string;
  label: string | null;
  file_path: string | null;
  start_line: number | null;
  end_line: number | null;
  extraction_method: string;
  verification_status: string;
  confidence: number;
  edge_metadata: Record<string, any>;
}

export interface ArchitectureCitation {
  file_path: string;
  start_line: number | null;
  end_line: number | null;
  extraction_method: string;
  verification_status: string;
  snippet?: string | null;
  component?: string | null;
  stable_id?: string | null;
}

export interface ArchitectureDiagram {
  id: number;
  repository_id: number;
  snapshot_id: number;
  diagram_type: DiagramType | string;
  title: string;
  description: string | null;
  scope: Record<string, any>;
  mermaid_code: string;
  is_custom: boolean;
  is_valid: boolean;
  validation_status: string;
  validation_errors: string[];
  repair_attempts: number;
  node_mapping: Record<string, string>;
  citations: ArchitectureCitation[];
  provider_info: Record<string, any>;
  created_at: string;
  updated_at: string;
}

export interface ComponentDetail {
  node: ArchitectureNode;
  incoming_edges: ArchitectureEdge[];
  outgoing_edges: ArchitectureEdge[];
  related_nodes: ArchitectureNode[];
  connected_apis: ArchitectureNode[];
  related_db_entities: ArchitectureNode[];
  appears_in_diagrams: { id: number; title: string; diagram_type: string }[];
  suggested_questions: string[];
  citations: ArchitectureCitation[];
  source_files?: string[];
  participation_summary?: string | null;
  database_interactions?: {
    operation: string;
    target_stable_id: string;
    target_name: string;
    verification_status: string;
    file_path?: string | null;
    start_line?: number | null;
    label?: string | null;
  }[];
}

export interface ComponentDependencies {
  root_node_id: string;
  depth: number;
  nodes: ArchitectureNode[];
  edges: ArchitectureEdge[];
  node_ids: string[];
  edge_ids: string[];
  has_cycles: boolean;
}

export interface ComponentSource {
  node_stable_id: string;
  file_path: string;
  language: string;
  start_line: number;
  end_line: number;
  total_lines: number;
  content: string;
  related_symbols: {
    stable_id: string;
    name: string;
    node_type: string;
    start_line: number | null;
    end_line: number | null;
  }[];
  source: string;
}

export interface ArchitectureChange {
  id: number;
  repository_id: number;
  from_snapshot_id: number | null;
  to_snapshot_id: number;
  change_type: "added" | "removed" | "modified" | "renamed" | string;
  category: string;
  entity_stable_id: string;
  entity_name: string;
  file_path: string | null;
  previous_file_path: string | null;
  summary: string;
  details: Record<string, any>;
  created_at: string;
}

export interface ArchitectureChangeExplanation {
  summary: string;
  confirmed_changes: string[];
  inferred_risks: string[];
  unknowns: string[];
  counts_by_type: Record<string, number>;
  counts_by_category: Record<string, number>;
  provider_info: Record<string, any>;
}

export interface DiagramMessage {
  id: number;
  conversation_id: number;
  role: "user" | "assistant" | string;
  content: string;
  citations: ArchitectureCitation[];
  message_metadata: {
    verified_facts?: string[];
    inferences?: string[];
    unknowns?: string[];
    provider_info?: Record<string, any>;
    node_stable_id?: string;
  };
  created_at: string;
}

export interface DiagramConversation {
  id: number;
  user_id: number;
  repository_id: number;
  diagram_id: number | null;
  node_stable_id: string;
  title: string;
  created_at: string;
  updated_at: string;
  messages: DiagramMessage[];
}

export interface DuplicateMatch {
  issue_id: number;
  issue_number: number;
  title: string;
  html_url: string;
  similarity_score: number;
  is_duplicate: boolean;
  explanation: string;
}

export interface DuplicateIssuesResponse {
  issue_id: number;
  issue_number: number;
  candidates: DuplicateMatch[];
}

export interface DraftReplyResponse {
  issue_id: number;
  issue_number: number;
  draft_reply: string;
  is_draft: boolean;
  referenced_files: string[];
  provider: string;
  model: string;
}

export interface SystemReadiness {
  status: "ok" | "degraded" | string;
  db: "ok" | "error" | string;
  qdrant: "disabled" | "healthy" | "degraded" | string;
  effective_retrieval_mode: string;
  circuit_breaker_state: string;
}
