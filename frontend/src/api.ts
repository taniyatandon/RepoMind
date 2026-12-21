import {
  AIExplanationResponse,
  ArchitectureChange,
  ArchitectureChangeExplanation,
  ArchitectureDiagram,
  ArchitectureEdge,
  ArchitectureNode,
  ArchitectureSnapshot,
  AuthResponse,
  ChatMessage,
  CodeIndexStatus,
  ComponentDependencies,
  ComponentDetail,
  ComponentSource,
  ConversationDetail,
  ConversationListResponse,
  ConversationSummary,
  DiagramConversation,
  DiagramType,
  DraftReplyResponse,
  DuplicateIssuesResponse,
  GlobalSearchResponse,
  IngestAcceptedResponse,
  IngestionJob,
  Issue,
  IssueAnalysis,
  PaginatedIssues,
  PaginatedPullRequests,
  PullRequest,
  PullRequestAnalysis,
  PullRequestAnalysisJobStatus,
  PullRequestChanges,
  Repository,
  SearchResultCodeChunk,
  SearchResultInvestigation,
  SystemReadiness,
  User,
} from "./types";

// VITE_API_BASE_URL may be the backend origin (https://x.up.railway.app) or
// the origin plus /api. Normalize so requests always hit `<origin>/api/...`
// exactly once. Unset -> "/api" (local dev proxy / nginx).
function resolveApiBase(raw: string | undefined): string {
  const trimmed = (raw || "").trim().replace(/\/+$/, "");
  if (!trimmed) return "/api";
  return /\/api$/.test(trimmed) ? trimmed : `${trimmed}/api`;
}

const API_BASE = resolveApiBase(import.meta.env.VITE_API_BASE_URL);

export function getAuthToken(): string | null {
  return localStorage.getItem("repomind_token");
}

export function setAuthToken(token: string) {
  localStorage.setItem("repomind_token", token);
}

export function clearAuthToken() {
  localStorage.removeItem("repomind_token");
  localStorage.removeItem("repomind_user");
}

export function getStoredUser(): User | null {
  const data = localStorage.getItem("repomind_user");
  if (!data) return null;
  try {
    return JSON.parse(data);
  } catch {
    return null;
  }
}

export function setStoredUser(user: User) {
  localStorage.setItem("repomind_user", JSON.stringify(user));
}

async function request<T>(
  endpoint: string,
  options: RequestInit = {},
  config?: { allowNotFound?: boolean }
): Promise<T> {
  const token = getAuthToken();
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    ...(options.headers as Record<string, string>),
  };

  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }

  const response = await fetch(`${API_BASE}${endpoint}`, {
    ...options,
    headers,
  });

  if (response.status === 404 && config?.allowNotFound) {
    return null as T;
  }

  const data = await response.json().catch(() => null);
  const normalizedEndpoint = endpoint.split("?")[0];
  const isCredentialSubmission =
    normalizedEndpoint === "/auth/login" || normalizedEndpoint === "/auth/register";

  if (response.status === 401 && !isCredentialSubmission) {
    // Genuinely expired or invalid session on authenticated requests
    clearAuthToken();
    window.dispatchEvent(new Event("repomind_unauthorized"));
    throw new Error("Session expired. Please log in again.");
  }

  if (!response.ok) {
    const rawDetail = data?.detail;
    const formattedDetail =
      typeof rawDetail === "string"
        ? rawDetail
        : Array.isArray(rawDetail)
          ? rawDetail
              .map((item: any) =>
                typeof item === "string" ? item : item?.msg || JSON.stringify(item)
              )
              .filter(Boolean)
              .join("; ")
          : rawDetail && typeof rawDetail === "object"
            ? rawDetail.message || rawDetail.msg || JSON.stringify(rawDetail)
            : "";
    const errorMsg = formattedDetail || `Error (${response.status}): ${response.statusText}`;
    throw new Error(errorMsg);
  }

  return data as T;
}

// Authentication
export async function apiRegister(email: string, password: string, username?: string): Promise<User> {
  return request<User>("/auth/register", {
    method: "POST",
    body: JSON.stringify({ email, password, username }),
  });
}

export async function apiLogin(email: string, password: string): Promise<AuthResponse> {
  const res = await request<AuthResponse>("/auth/login", {
    method: "POST",
    body: JSON.stringify({ email, password }),
  });
  setAuthToken(res.access_token);
  setStoredUser(res.user);
  return res;
}

export async function apiGetMe(): Promise<User> {
  return request<User>("/auth/me");
}

export async function apiLogout(): Promise<void> {
  const token = getAuthToken();
  if (!token) return;
  try {
    await fetch(`${API_BASE}/auth/logout`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
      },
      keepalive: true,
    });
  } catch {
    // Best-effort server-side revocation; caller clears local session immediately
  }
}

// Repositories
export async function apiListRepositories(): Promise<Repository[]> {
  return request<Repository[]>("/repositories");
}

export async function apiGetRepository(id: number): Promise<Repository> {
  return request<Repository>(`/repositories/${id}`);
}

export async function apiAddRepository(repoUrlOrName: string): Promise<IngestAcceptedResponse> {
  return request<IngestAcceptedResponse>("/repositories", {
    method: "POST",
    body: JSON.stringify({ repo_url_or_name: repoUrlOrName }),
  });
}

export async function apiDeleteRepository(id: number): Promise<{ message: string }> {
  return request<{ message: string }>(`/repositories/${id}`, {
    method: "DELETE",
  });
}

export async function apiSyncRepository(id: number): Promise<IngestAcceptedResponse> {
  return request<IngestAcceptedResponse>(`/repositories/${id}/sync`, {
    method: "POST",
  });
}

// Ingestion Jobs
export async function apiGetJobStatus(jobId: number): Promise<IngestionJob> {
  return request<IngestionJob>(`/jobs/${jobId}`);
}

// Issues
export async function apiGetRepositoryIssues(
  repoId: number,
  params: {
    page?: number;
    per_page?: number;
    status?: string;
    label?: string;
    title?: string;
  }
): Promise<PaginatedIssues> {
  const query = new URLSearchParams();
  if (params.page) query.append("page", params.page.toString());
  if (params.per_page) query.append("per_page", params.per_page.toString());
  if (params.status && params.status !== "all") query.append("status", params.status);
  if (params.label && params.label !== "all") query.append("label", params.label);
  if (params.title && params.title.trim()) query.append("title", params.title.trim());

  return request<PaginatedIssues>(`/repositories/${repoId}/issues?${query.toString()}`);
}

export async function apiGetRepositoryLabels(repoId: number): Promise<string[]> {
  return request<string[]>(`/repositories/${repoId}/labels`);
}

export async function apiGetIssueDetails(issueId: number): Promise<Issue> {
  return request<Issue>(`/issues/${issueId}`);
}

export async function apiGetIssueByNumber(repoId: number, issueNumber: number): Promise<Issue> {
  return request<Issue>(`/repositories/${repoId}/issues/by-number/${issueNumber}`);
}

// Issue Intelligence & Debugging (Evaluation 2)
export async function apiDiagnoseIssue(issueId: number): Promise<IssueAnalysis> {
  return request<IssueAnalysis>(`/issues/${issueId}/diagnose`, {
    method: "POST",
  });
}

export async function apiGetIssueAnalysis(issueId: number): Promise<IssueAnalysis | null> {
  return request<IssueAnalysis | null>(`/issues/${issueId}/analysis`, {}, { allowNotFound: true });
}

export interface BatchTriageResponse {
  repository_id?: number;
  status?: "idle" | "running" | "completed" | "failed" | string;
  message: string;
  total_candidates?: number;
  processed?: number;
  total_analyzed: number;
  skipped_count?: number;
  failed_count?: number;
  remaining_pending?: number;
  error?: string | null;
}

export async function apiTriageAllRepoIssues(
  repoId: number,
  options?: { background?: boolean; limit?: number; force?: boolean }
): Promise<BatchTriageResponse> {
  const params = new URLSearchParams();
  if (options?.background) params.append("background", "true");
  if (options?.limit) params.append("limit", options.limit.toString());
  if (options?.force) params.append("force", "true");
  const qs = params.toString();
  return request<BatchTriageResponse>(
    `/repositories/${repoId}/triage-all${qs ? `?${qs}` : ""}`,
    {
      method: "POST",
    }
  );
}

export async function apiGetBatchTriageStatus(repoId: number): Promise<BatchTriageResponse> {
  return request<BatchTriageResponse>(`/repositories/${repoId}/triage-status`);
}

// Pull Requests (Evaluation 2 Extended Ingestion)
export async function apiGetRepositoryPullRequests(
  repoId: number,
  params: {
    page?: number;
    per_page?: number;
    status?: string;
    title?: string;
  }
): Promise<PaginatedPullRequests> {
  const query = new URLSearchParams();
  if (params.page) query.append("page", params.page.toString());
  if (params.per_page) query.append("per_page", params.per_page.toString());
  if (params.status && params.status !== "all") query.append("status", params.status);
  if (params.title && params.title.trim()) query.append("title", params.title.trim());

  return request<PaginatedPullRequests>(`/repositories/${repoId}/pulls?${query.toString()}`);
}

export async function apiGetPullRequestDetails(prId: number): Promise<PullRequest> {
  return request<PullRequest>(`/pulls/${prId}`);
}

export async function apiGetPullRequestChanges(
  prId: number,
  autoSync: boolean = true
): Promise<PullRequestChanges> {
  return request<PullRequestChanges>(`/pulls/${prId}/changes?auto_sync=${autoSync}`);
}

export async function apiSyncPullRequestDiffs(prId: number): Promise<PullRequestChanges> {
  return request<PullRequestChanges>(`/pulls/${prId}/sync-diffs`, {
    method: "POST",
  });
}

export async function apiGetPullRequestAnalysis(prId: number): Promise<PullRequestAnalysis | null> {
  return request<PullRequestAnalysis | null>(`/pulls/${prId}/analysis`, {}, { allowNotFound: true });
}

export async function apiAnalyzePullRequest(
  prId: number,
  options?: { force?: boolean; background?: boolean; autoSync?: boolean }
): Promise<PullRequestAnalysis | PullRequestAnalysisJobStatus> {
  const params = new URLSearchParams();
  if (options?.force) params.append("force", "true");
  if (options?.background) params.append("background", "true");
  if (options?.autoSync === false) params.append("auto_sync", "false");
  const qs = params.toString();
  return request<PullRequestAnalysis | PullRequestAnalysisJobStatus>(
    `/pulls/${prId}/analyze${qs ? `?${qs}` : ""}`,
    {
      method: "POST",
    }
  );
}

export async function apiGetPullRequestAnalysisStatus(
  prId: number
): Promise<PullRequestAnalysisJobStatus> {
  return request<PullRequestAnalysisJobStatus>(`/pulls/${prId}/analysis-status`);
}

// Global Search (Phase 1 & Phase 2)
export async function apiGlobalSearch(
  query: string,
  limit: number = 6,
  mode: string = "all",
  repository_id?: number,
  signal?: AbortSignal
): Promise<GlobalSearchResponse> {
  const params = new URLSearchParams({
    q: query.trim(),
    limit: limit.toString(),
    mode,
  });
  if (repository_id) {
    params.append("repository_id", repository_id.toString());
  }
  return request<GlobalSearchResponse>(`/search?${params.toString()}`, { signal });
}

export async function apiSearchCode(
  query: string,
  limit: number = 6,
  repository_id?: number,
  signal?: AbortSignal
): Promise<SearchResultCodeChunk[]> {
  const params = new URLSearchParams({
    q: query.trim(),
    limit: limit.toString(),
  });
  if (repository_id) {
    params.append("repository_id", repository_id.toString());
  }
  return request<SearchResultCodeChunk[]>(`/search/code?${params.toString()}`, { signal });
}

export async function apiSearchInvestigations(
  query: string,
  limit: number = 6,
  repository_id?: number,
  signal?: AbortSignal
): Promise<SearchResultInvestigation[]> {
  const params = new URLSearchParams({
    q: query.trim(),
    limit: limit.toString(),
  });
  if (repository_id) {
    params.append("repository_id", repository_id.toString());
  }
  return request<SearchResultInvestigation[]>(`/search/investigations?${params.toString()}`, { signal });
}

export async function apiExplainCode(
  query: string,
  repository_id?: number
): Promise<AIExplanationResponse> {
  return request<AIExplanationResponse>("/search/explain", {
    method: "POST",
    body: JSON.stringify({
      query: query.trim(),
      repository_id: repository_id || null,
    }),
  });
}

// Repository Code Indexing (Phase 2)
export async function apiGetRepoIndexStatus(repoId: number): Promise<CodeIndexStatus> {
  return request<CodeIndexStatus>(`/repositories/${repoId}/indexing-status`);
}

export async function apiIndexRepoCode(
  repoId: number,
  options?: { background?: boolean }
): Promise<CodeIndexStatus> {
  const qs = options?.background ? "?background=true" : "";
  return request<CodeIndexStatus>(`/repositories/${repoId}/index-code${qs}`, {
    method: "POST",
  });
}



// Persistent Conversations & Chat History (Phase 2.3B)
export async function apiCreateConversation(
  title?: string,
  repository_id?: number
): Promise<ConversationDetail> {
  return request<ConversationDetail>("/conversations", {
    method: "POST",
    body: JSON.stringify({
      title: title || null,
      repository_id: repository_id || null,
    }),
  });
}

export async function apiListConversations(
  repository_id?: number,
  limit: number = 20,
  offset: number = 0
): Promise<ConversationListResponse> {
  const params = new URLSearchParams({
    limit: limit.toString(),
    offset: offset.toString(),
  });
  if (repository_id) {
    params.append("repository_id", repository_id.toString());
  }
  return request<ConversationListResponse>(`/conversations?${params.toString()}`);
}

export async function apiGetConversation(conversationId: number): Promise<ConversationDetail> {
  return request<ConversationDetail>(`/conversations/${conversationId}`);
}

export async function apiSendMessage(
  conversationId: number,
  content: string
): Promise<ChatMessage> {
  return request<ChatMessage>(`/conversations/${conversationId}/messages`, {
    method: "POST",
    body: JSON.stringify({ content }),
  });
}

export async function apiRenameConversation(
  conversationId: number,
  title: string
): Promise<ConversationSummary> {
  return request<ConversationSummary>(`/conversations/${conversationId}`, {
    method: "PATCH",
    body: JSON.stringify({ title }),
  });
}

export async function apiDeleteConversation(
  conversationId: number
): Promise<{ success: boolean; id: number }> {
  return request<{ success: boolean; id: number }>(`/conversations/${conversationId}`, {
    method: "DELETE",
  });
}

// Phase 3: Repository Architecture Intelligence
export async function apiGetArchitectureStatus(): Promise<{
  enabled: boolean;
  max_files: number;
  max_nodes_per_diagram: number;
}> {
  return request("/architecture/status");
}

export async function apiAnalyzeArchitecture(
  repoId: number,
  options?: { force_refresh?: boolean; generate_diagrams?: boolean; max_files?: number }
): Promise<ArchitectureSnapshot> {
  return request<ArchitectureSnapshot>(`/architecture/repositories/${repoId}/analyze`, {
    method: "POST",
    body: JSON.stringify(options || {}),
  });
}

export async function apiListArchitectureSnapshots(repoId: number): Promise<ArchitectureSnapshot[]> {
  return request<ArchitectureSnapshot[]>(`/architecture/repositories/${repoId}/snapshots`);
}

export async function apiGetSnapshotGraph(
  repoId: number,
  snapshotId: number
): Promise<{
  snapshot: ArchitectureSnapshot;
  nodes: ArchitectureNode[];
  edges: ArchitectureEdge[];
}> {
  return request(`/architecture/repositories/${repoId}/snapshots/${snapshotId}/graph`);
}

export async function apiListArchitectureDiagrams(
  repoId: number,
  snapshotId?: number
): Promise<ArchitectureDiagram[]> {
  const qs = snapshotId ? `?snapshot_id=${snapshotId}` : "";
  return request<ArchitectureDiagram[]>(`/architecture/repositories/${repoId}/diagrams${qs}`);
}

export async function apiGenerateCustomDiagram(
  repoId: number,
  payload: {
    diagram_type: DiagramType;
    prompt: string;
    scope_type: "entire_repository" | "module" | "files" | "api_layer" | "database_layer";
    selected_modules?: string[];
    selected_files?: string[];
    provider_mode?: "auto" | "gemini" | "ollama";
  },
  snapshotId?: number
): Promise<ArchitectureDiagram> {
  const qs = snapshotId ? `?snapshot_id=${snapshotId}` : "";
  return request<ArchitectureDiagram>(`/architecture/repositories/${repoId}/diagrams/custom${qs}`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function apiUpdateDiagram(
  repoId: number,
  diagramId: number,
  payload: { title?: string; mermaid_code: string }
): Promise<ArchitectureDiagram> {
  return request<ArchitectureDiagram>(`/architecture/repositories/${repoId}/diagrams/${diagramId}`, {
    method: "PATCH",
    body: JSON.stringify(payload),
  });
}

export async function apiDeleteDiagram(repoId: number, diagramId: number): Promise<void> {
  return request<void>(`/architecture/repositories/${repoId}/diagrams/${diagramId}`, {
    method: "DELETE",
  });
}

export async function apiGetComponentDetail(
  repoId: number,
  nodeId: string,
  snapshotId?: number
): Promise<ComponentDetail> {
  const params = new URLSearchParams({ node_id: nodeId });
  if (snapshotId) params.set("snapshot_id", String(snapshotId));
  return request<ComponentDetail>(`/architecture/repositories/${repoId}/components/detail?${params.toString()}`);
}

export async function apiGetComponentDependencies(
  repoId: number,
  nodeId: string,
  depth: number = 1,
  snapshotId?: number
): Promise<ComponentDependencies> {
  const params = new URLSearchParams({ node_id: nodeId, depth: String(depth) });
  if (snapshotId) params.set("snapshot_id", String(snapshotId));
  return request<ComponentDependencies>(
    `/architecture/repositories/${repoId}/components/dependencies?${params.toString()}`
  );
}

export async function apiGetComponentSource(
  repoId: number,
  nodeId: string,
  snapshotId?: number
): Promise<ComponentSource> {
  const params = new URLSearchParams({ node_id: nodeId });
  if (snapshotId) params.set("snapshot_id", String(snapshotId));
  return request<ComponentSource>(`/architecture/repositories/${repoId}/components/source?${params.toString()}`);
}

export async function apiGetComponentConversation(
  repoId: number,
  nodeId: string,
  diagramId?: number
): Promise<DiagramConversation | null> {
  const params = new URLSearchParams({ node_id: nodeId });
  if (diagramId) params.set("diagram_id", String(diagramId));
  return request<DiagramConversation | null>(
    `/architecture/repositories/${repoId}/components/conversation?${params.toString()}`
  );
}

export async function apiClearComponentConversation(
  repoId: number,
  nodeId: string,
  diagramId?: number
): Promise<void> {
  const params = new URLSearchParams({ node_id: nodeId });
  if (diagramId) params.set("diagram_id", String(diagramId));
  return request<void>(`/architecture/repositories/${repoId}/components/conversation?${params.toString()}`, {
    method: "DELETE",
  });
}

export async function apiAskComponentQuestion(
  repoId: number,
  nodeId: string,
  payload: { question: string; diagram_id?: number; provider_mode?: "auto" | "gemini" | "ollama" },
  snapshotId?: number
): Promise<DiagramConversation> {
  const params = new URLSearchParams({ node_id: nodeId });
  if (snapshotId) params.set("snapshot_id", String(snapshotId));
  return request<DiagramConversation>(
    `/architecture/repositories/${repoId}/components/ask?${params.toString()}`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    }
  );
}

export async function apiListArchitectureChanges(
  repoId: number,
  fromSnapshotId?: number,
  toSnapshotId?: number
): Promise<ArchitectureChange[]> {
  const params = new URLSearchParams();
  if (fromSnapshotId) params.set("from_snapshot_id", String(fromSnapshotId));
  if (toSnapshotId) params.set("to_snapshot_id", String(toSnapshotId));
  const qs = params.toString();
  return request<ArchitectureChange[]>(`/architecture/repositories/${repoId}/changes${qs ? `?${qs}` : ""}`);
}

export async function apiCompareSnapshots(
  repoId: number,
  fromSnapshotId: number,
  toSnapshotId: number
): Promise<ArchitectureChange[]> {
  return request<ArchitectureChange[]>(`/architecture/repositories/${repoId}/changes/compare`, {
    method: "POST",
    body: JSON.stringify({ from_snapshot_id: fromSnapshotId, to_snapshot_id: toSnapshotId }),
  });
}

export async function apiExplainArchitectureChanges(
  repoId: number,
  fromSnapshotId?: number,
  toSnapshotId?: number
): Promise<ArchitectureChangeExplanation> {
  return request<ArchitectureChangeExplanation>(`/architecture/repositories/${repoId}/changes/explain`, {
    method: "POST",
    body: JSON.stringify({
      from_snapshot_id: fromSnapshotId ?? null,
      to_snapshot_id: toSnapshotId ?? null,
    }),
  });
}

export async function apiGetIssueDuplicates(issueId: number): Promise<DuplicateIssuesResponse> {
  return request<DuplicateIssuesResponse>(`/issues/${issueId}/duplicates`);
}

export async function apiGetIssueDraftReply(issueId: number): Promise<DraftReplyResponse> {
  return request<DraftReplyResponse>(`/issues/${issueId}/draft-reply`);
}

export async function apiGetReadiness(): Promise<SystemReadiness> {
  return request<SystemReadiness>("/health/readiness");
}
