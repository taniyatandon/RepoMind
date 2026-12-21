import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  apiCreateConversation,
  apiDeleteConversation,
  apiGetConversation,
  apiListConversations,
  apiRenameConversation,
  apiSendMessage,
} from "../api";
import { MarkdownRenderer } from "./MarkdownRenderer";
import { useFeedback } from "./FeedbackContext";
import "./ChatExplorer.css";
import {
  ChatCodeCitation,
  ChatMessage,
  ConversationDetail,
  ConversationSummary,
  Repository,
  User,
} from "../types";
import {
  AlertCircle,
  ArrowRight,
  Bot,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Code2,
  Copy,
  Edit2,
  FileCode,
  FolderGit2,
  Loader2,
  MessageSquare,
  MessageSquarePlus,
  PanelLeft,
  Plus,
  Send,
  Sparkles,
  Trash2,
  User as UserIcon,
  X,
} from "lucide-react";

interface ChatExplorerProps {
  user: User | null;
  repositories: Repository[];
  selectedRepo: Repository | null;
  onSelectRepo?: (repo: Repository | null) => void;
  onOpenAuth?: (mode: "login" | "register") => void;
}

/** Strips Markdown syntax markers for clean plaintext conversation sidebar previews. */
function stripMarkdownPreview(raw: string): string {
  return raw
    .replace(/```[\s\S]*?```/g, "[code]")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/`/g, "")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/^#{1,6}\s+/gm, "")
    .replace(/^\s*[-*+]\s+/gm, "")
    .replace(/^>\s+/gm, "")
    .replace(/[*~]+/g, "")
    .replace(/(^|\s)_+([^_\n]+?)_+(?=\s|[.,:;!?]|$)/g, "$1$2")
    .replace(/\s+/g, " ")
    .trim();
}

export const ChatExplorer: React.FC<ChatExplorerProps> = ({
  user,
  repositories,
  selectedRepo,
  onSelectRepo,
  onOpenAuth,
}) => {
  const { notify, confirm } = useFeedback();
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [loadingList, setLoadingList] = useState(false);
  const [listError, setListError] = useState<string | null>(null);

  const [activeConversationId, setActiveConversationId] = useState<number | null>(null);
  const [activeConversation, setActiveConversation] = useState<ConversationDetail | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [detailError, setDetailError] = useState<string | null>(null);

  const [inputQuery, setInputQuery] = useState("");
  const [creating, setCreating] = useState(false);
  const [sending, setSending] = useState(false);
  const [sendError, setSendError] = useState<string | null>(null);

  const [filterRepoId, setFilterRepoId] = useState<number | null>(selectedRepo?.id ?? null);
  const [renamingId, setRenamingId] = useState<number | null>(null);
  const [renameText, setRenameText] = useState("");
  const [copiedSnippetIdx, setCopiedSnippetIdx] = useState<string | null>(null);

  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [collapsedCitations, setCollapsedCitations] = useState<Record<number, boolean>>({});

  const messagesEndRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const listRequestSeqRef = useRef(0);
  const detailRequestSeqRef = useRef(0);
  const activeConversationIdRef = useRef<number | null>(null);
  const creatingRef = useRef(false);
  const sendingRef = useRef(false);

  useEffect(() => {
    activeConversationIdRef.current = activeConversationId;
  }, [activeConversationId]);

  // Sync filter with active repo selection from parent
  useEffect(() => {
    setFilterRepoId(selectedRepo?.id ?? null);
  }, [selectedRepo]);

  // Close narrow-pane drawer on Escape
  useEffect(() => {
    if (!sidebarOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setSidebarOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [sidebarOpen]);

  // Keep textarea height synced cleanly when cleared
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    if (!inputQuery) {
      el.style.height = "auto";
    }
  }, [inputQuery]);

  const openConversation = useCallback(async (convId: number): Promise<ConversationDetail | null> => {
    const seq = ++detailRequestSeqRef.current;
    activeConversationIdRef.current = convId;
    setActiveConversationId(convId);
    setLoadingDetail(true);
    setDetailError(null);
    setSidebarOpen(false);
    try {
      const detail = await apiGetConversation(convId);
      if (seq !== detailRequestSeqRef.current) return null;
      setActiveConversation(detail);
      setTimeout(() => {
        textareaRef.current?.focus();
      }, 50);
      return detail;
    } catch (err: any) {
      if (seq !== detailRequestSeqRef.current) return null;
      console.warn("Failed to load conversation:", err);
      setDetailError(err.message || "Failed to load conversation.");
      return null;
    } finally {
      if (seq === detailRequestSeqRef.current) {
        setLoadingDetail(false);
      }
    }
  }, []);

  const refreshConversationList = useCallback(
    async (repoId: number | null) => {
      if (!user) return [];
      const seq = ++listRequestSeqRef.current;
      try {
        const res = await apiListConversations(repoId ?? undefined, 50, 0);
        if (seq !== listRequestSeqRef.current) return null;
        setConversations(res.items);
        return res.items;
      } catch (err) {
        console.warn("Failed to refresh conversations:", err);
        return null;
      }
    },
    [user]
  );

  // Load conversations list
  const loadConversations = useCallback(
    async (preferredIdToSelect?: number, repoIdOverride?: number | null) => {
      if (!user) return;
      const seq = ++listRequestSeqRef.current;
      const effectiveRepoId = repoIdOverride !== undefined ? repoIdOverride : filterRepoId;
      setLoadingList(true);
      setListError(null);
      try {
        const res = await apiListConversations(effectiveRepoId ?? undefined, 50, 0);
        if (seq !== listRequestSeqRef.current) return;
        setConversations(res.items);

        const targetId = preferredIdToSelect ?? activeConversationIdRef.current;
        if (targetId && res.items.some((c) => c.id === targetId)) {
          await openConversation(targetId);
        } else if (res.items.length > 0 && !activeConversationIdRef.current) {
          await openConversation(res.items[0].id);
        } else if (res.items.length === 0) {
          detailRequestSeqRef.current += 1;
          activeConversationIdRef.current = null;
          setActiveConversation(null);
          setActiveConversationId(null);
          setLoadingDetail(false);
        }
      } catch (err: any) {
        if (seq !== listRequestSeqRef.current) return;
        console.warn("Failed to load conversations:", err);
        setListError(err.message || "Failed to load conversations.");
      } finally {
        if (seq === listRequestSeqRef.current) {
          setLoadingList(false);
        }
      }
    },
    [user, filterRepoId, openConversation]
  );

  useEffect(() => {
    loadConversations();
  }, [loadConversations]);

  // Scroll to bottom on new message
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView?.({ behavior: "smooth" });
  }, [activeConversation?.messages, sending]);

  const handleSendMessageToConv = async (
    convId: number,
    textToSend: string,
    seededConversation?: ConversationDetail
  ) => {
    const q = textToSend.trim();
    if (!q || sendingRef.current) return;

    sendingRef.current = true;
    setSending(true);
    setSendError(null);

    // Optimistic user message insertion (safe against null/stale closure state)
    const optimisticUserMsg: ChatMessage = {
      id: -Date.now(),
      conversation_id: convId,
      role: "user",
      content: q,
      created_at: new Date().toISOString(),
    };

    setActiveConversation((prev) => {
      const base =
        prev && prev.id === convId
          ? prev
          : seededConversation && seededConversation.id === convId
          ? seededConversation
          : null;
      if (!base) return prev;
      return {
        ...base,
        messages: [...base.messages, optimisticUserMsg],
      };
    });

    setInputQuery("");

    try {
      await apiSendMessage(convId, q);
      // Reload full conversation to ensure accurate timestamps and IDs
      const detailSeq = ++detailRequestSeqRef.current;
      const freshDetail = await apiGetConversation(convId);
      if (detailSeq === detailRequestSeqRef.current && activeConversationIdRef.current === convId) {
        setActiveConversation(freshDetail);
      }
      // Refresh list to update message count and preview
      await refreshConversationList(filterRepoId);
    } catch (err: any) {
      console.warn("Failed to send message:", err);
      setSendError(err.message || "Failed to send message.");
      if (activeConversationIdRef.current === convId) {
        await openConversation(convId);
      }
    } finally {
      sendingRef.current = false;
      setSending(false);
    }
  };

  const handleCreateNew = async (initialQuestion?: string) => {
    if (!user) {
      onOpenAuth?.("login");
      return;
    }
    if (creatingRef.current || sendingRef.current) return;

    creatingRef.current = true;
    setCreating(true);
    setDetailError(null);
    setSendError(null);
    setSidebarOpen(false);

    try {
      const newConv = await apiCreateConversation(undefined, filterRepoId ?? undefined);
      // Invalidate any pending older list/detail fetches so they cannot clobber the new conversation
      listRequestSeqRef.current += 1;
      detailRequestSeqRef.current += 1;
      activeConversationIdRef.current = newConv.id;
      setActiveConversationId(newConv.id);
      setActiveConversation(newConv);
      setLoadingDetail(false);
      setConversations((prev) => [
        {
          id: newConv.id,
          user_id: newConv.user_id,
          repository_id: newConv.repository_id,
          repository_name: newConv.repository_name,
          title: newConv.title,
          created_at: newConv.created_at,
          updated_at: newConv.updated_at,
          message_count: newConv.messages.length,
          last_message_preview: null,
        },
        ...prev.filter((c) => c.id !== newConv.id),
      ]);

      if (initialQuestion && initialQuestion.trim()) {
        await handleSendMessageToConv(newConv.id, initialQuestion, newConv);
      } else {
        await refreshConversationList(filterRepoId);
        setTimeout(() => {
          textareaRef.current?.focus();
        }, 50);
      }
    } catch (err: any) {
      setDetailError(err.message || "Failed to create conversation.");
    } finally {
      creatingRef.current = false;
      setCreating(false);
    }
  };

  const handleDelete = async (e: React.MouseEvent, convId: number) => {
    e.stopPropagation();
    const targetConv = conversations.find((c) => c.id === convId);
    const confirmed = await confirm({
      title: "Delete conversation?",
      message: targetConv?.title
        ? `Are you sure you want to delete "${targetConv.title}"? All messages in this conversation will be permanently removed.`
        : "Are you sure you want to delete this conversation? All messages will be permanently removed.",
      confirmLabel: "Delete Conversation",
      cancelLabel: "Keep",
      variant: "danger",
    });
    if (!confirmed) return;

    try {
      await apiDeleteConversation(convId);
      if (activeConversationIdRef.current === convId) {
        activeConversationIdRef.current = null;
        setActiveConversation(null);
        setActiveConversationId(null);
      }
      await loadConversations();
      notify("success", "Conversation deleted.");
    } catch (err: any) {
      const msg = err?.message || "Failed to delete conversation.";
      setDetailError(msg);
      notify("error", msg);
    }
  };

  const handleStartRename = (e: React.MouseEvent, conv: ConversationSummary) => {
    e.stopPropagation();
    setRenamingId(conv.id);
    setRenameText(conv.title);
  };

  const handleSaveRename = async (convId: number) => {
    if (!renameText.trim()) {
      setRenamingId(null);
      return;
    }
    try {
      await apiRenameConversation(convId, renameText.trim());
      setRenamingId(null);
      await refreshConversationList(filterRepoId);
      setActiveConversation((prev) =>
        prev && prev.id === convId ? { ...prev, title: renameText.trim() } : prev
      );
      notify("success", "Conversation renamed.");
    } catch (err: any) {
      const msg = err?.message || "Failed to rename conversation.";
      setDetailError(msg);
      notify("error", msg);
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeConversationId) {
      handleCreateNew(inputQuery);
    } else {
      handleSendMessageToConv(activeConversationId, inputQuery);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSubmit(e);
    }
  };

  const handleTextareaChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    setInputQuery(e.target.value);
    const el = e.target;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  };

  const copyCitation = (snippet: string, uniqueKey: string) => {
    navigator.clipboard?.writeText(snippet);
    setCopiedSnippetIdx(uniqueKey);
    setTimeout(() => setCopiedSnippetIdx(null), 2000);
  };

  const toggleCitations = (msgId: number) => {
    setCollapsedCitations((prev) => ({ ...prev, [msgId]: !prev[msgId] }));
  };

  if (!user) {
    return (
      <div className="lisso-card" style={{ display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", minHeight: "55vh", textAlign: "center", padding: "2.5rem" }}>
        <div className="chat-empty-icon">
          <Bot size={22} aria-hidden="true" />
        </div>
        <h2 style={{ fontFamily: "var(--font-display)", fontSize: "1.25rem", fontWeight: 700, color: "var(--text-primary)", marginBottom: "0.45rem" }}>
          Sign In to Access Persistent AI Chat
        </h2>
        <p style={{ color: "var(--text-secondary)", fontSize: "0.875rem", maxWidth: "440px", marginBottom: "1.4rem", lineHeight: 1.55 }}>
          RepoMind preserves your engineering conversations across sessions, grounded in real source files with verified line-level citations.
        </p>
        <button type="button" className="btn btn-primary" onClick={() => onOpenAuth?.("login")}>
          Sign In / Create Account
        </button>
      </div>
    );
  }

  const activeRepoLabel =
    activeConversation?.repository_name ||
    repositories.find((r) => r.id === filterRepoId)?.full_name ||
    null;

  const starterPrompts = activeRepoLabel
    ? [
        `Explain the architecture and main components of ${activeRepoLabel}.`,
        "How is user authentication and session management implemented?",
        "Where are the core database models and persistence logic defined?",
        "How does error handling and validation work across API endpoints?",
      ]
    : [
        "Explain the architecture and main entry points across my repositories.",
        "How is authentication or token validation implemented?",
        "Where are core database models or business calculations defined?",
        "How do API handlers validate inputs and handle errors?",
      ];

  return (
    <div className="chat-shell-container">
      <div className="chat-shell">
        {/* Narrow-viewport backdrop */}
        <div
          className={`chat-drawer-backdrop ${sidebarOpen ? "is-open" : ""}`}
          onClick={() => setSidebarOpen(false)}
          aria-hidden="true"
        />

        {/* Sidebar: Conversation History */}
        <aside
          className={`chat-sidebar ${sidebarOpen ? "is-open" : ""}`}
          aria-label="Conversation history"
        >
          <div className="chat-sidebar-header">
            <div className="chat-sidebar-title-row">
              <div className="chat-sidebar-heading">
                <MessageSquare size={15} color="var(--accent-primary-hover)" aria-hidden="true" />
                <h2>Conversations</h2>
                {conversations.length > 0 && (
                  <span className="chat-count-pill">{conversations.length}</span>
                )}
              </div>

              <div style={{ display: "flex", alignItems: "center", gap: "0.35rem" }}>
                <button
                  type="button"
                  className="btn btn-primary btn-xs"
                  disabled={creating || sending}
                  onClick={() => handleCreateNew()}
                  aria-label="Start new conversation"
                >
                  <Plus size={13} aria-hidden="true" />
                  <span>New</span>
                </button>
                <button
                  type="button"
                  className="chat-icon-action chat-sidebar-close-btn"
                  onClick={() => setSidebarOpen(false)}
                  aria-label="Close conversation drawer"
                >
                  <X size={15} aria-hidden="true" />
                </button>
              </div>
            </div>

            {/* Repository Scope Selector */}
            <div className="chat-scope-box">
              <FolderGit2 size={14} color="var(--text-muted)" style={{ flexShrink: 0 }} aria-hidden="true" />
              <label htmlFor="chat-repo-scope" className="chat-visually-hidden">
                Repository scope
              </label>
              <select
                id="chat-repo-scope"
                value={filterRepoId || ""}
                onChange={(e) => {
                  const val = e.target.value ? parseInt(e.target.value, 10) : null;
                  activeConversationIdRef.current = null;
                  setActiveConversationId(null);
                  setActiveConversation(null);
                  setFilterRepoId(val);
                  const matched = repositories.find((r) => r.id === val) || null;
                  onSelectRepo?.(matched);
                }}
                className="chat-scope-select"
              >
                <option value="">All Repositories</option>
                {repositories.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.full_name}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="chat-sidebar-list">
            {loadingList && conversations.length === 0 ? (
              <div style={{ display: "flex", justifyContent: "center", padding: "2.25rem", color: "var(--text-muted)" }}>
                <Loader2 size={18} className="spin" aria-label="Loading conversations" />
              </div>
            ) : listError ? (
              <div role="alert" style={{ padding: "1rem", color: "var(--danger-text)", fontSize: "0.8rem", textAlign: "center" }}>
                {listError}
              </div>
            ) : conversations.length === 0 ? (
              <div style={{ padding: "2.25rem 1rem", textAlign: "center", color: "var(--text-muted)", fontSize: "0.8rem" }}>
                <MessageSquarePlus size={22} style={{ opacity: 0.45, margin: "0 auto 0.5rem" }} aria-hidden="true" />
                <div style={{ fontWeight: 500, color: "var(--text-secondary)" }}>No conversations yet</div>
                <div style={{ fontSize: "0.73rem", marginTop: "0.25rem" }}>
                  Ask a question or select a prompt to start.
                </div>
              </div>
            ) : (
              conversations.map((conv) => {
                const isActive = conv.id === activeConversationId;
                const isRenaming = renamingId === conv.id;
                const cleanPreview = conv.last_message_preview
                  ? stripMarkdownPreview(conv.last_message_preview)
                  : null;

                return (
                  <div
                    key={conv.id}
                    className={`chat-conv-row ${isActive ? "is-active" : ""}`}
                  >
                    {isRenaming ? (
                      <input
                        type="text"
                        value={renameText}
                        onChange={(e) => setRenameText(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") handleSaveRename(conv.id);
                          if (e.key === "Escape") setRenamingId(null);
                        }}
                        onBlur={() => handleSaveRename(conv.id)}
                        autoFocus
                        aria-label="Conversation title"
                        className="chat-rename-input"
                      />
                    ) : (
                      <button
                        type="button"
                        className="chat-conv-select"
                        onClick={() => openConversation(conv.id)}
                        aria-current={isActive ? "true" : undefined}
                      >
                        <span className="chat-conv-title">{conv.title}</span>

                        <span className="chat-conv-meta">
                          {conv.repository_name ? (
                            <span className="chat-conv-repo-tag">
                              <FolderGit2 size={10} aria-hidden="true" />
                              <span>{conv.repository_name.split("/").pop()}</span>
                            </span>
                          ) : (
                            <span>All Repositories</span>
                          )}
                          <span>
                            {new Date(conv.updated_at).toLocaleDateString(undefined, {
                              month: "short",
                              day: "numeric",
                            })}
                          </span>
                        </span>

                        {cleanPreview && (
                          <span className="chat-conv-preview">{cleanPreview}</span>
                        )}
                      </button>
                    )}

                    {!isRenaming && (
                      <div className="chat-conv-actions">
                        <button
                          type="button"
                          className="chat-icon-action"
                          onClick={(e) => handleStartRename(e, conv)}
                          aria-label={`Rename conversation ${conv.title}`}
                        >
                          <Edit2 size={12} aria-hidden="true" />
                        </button>
                        <button
                          type="button"
                          className="chat-icon-action is-danger"
                          onClick={(e) => handleDelete(e, conv.id)}
                          aria-label={`Delete conversation ${conv.title}`}
                        >
                          <Trash2 size={12} aria-hidden="true" />
                        </button>
                      </div>
                    )}
                  </div>
                );
              })
            )}
          </div>
        </aside>

        {/* Main Chat Workspace */}
        <section className="chat-main" aria-label="Chat workspace">
          {/* Workspace Header */}
          <header className="chat-header">
            <div className="chat-header-left">
              <button
                type="button"
                className="chat-history-toggle"
                onClick={() => setSidebarOpen(true)}
                aria-label="Open conversations sidebar"
                aria-expanded={sidebarOpen}
              >
                <PanelLeft size={14} aria-hidden="true" />
                <span>History</span>
              </button>

              <div className="chat-bot-emblem" aria-hidden="true">
                <Bot size={17} />
              </div>

              <div className="chat-header-titles">
                <h2>{activeConversation?.title || "AI Code Assistant"}</h2>
                <div className="chat-header-sub">
                  {activeConversation?.repository_name ? (
                    <span className="chat-header-scope-pill">
                      <FolderGit2 size={11} aria-hidden="true" />
                      <span>{activeConversation.repository_name}</span>
                    </span>
                  ) : (
                    <span className="chat-header-scope-pill">
                      <FolderGit2 size={11} aria-hidden="true" />
                      <span>All Repositories (Cross-Repo)</span>
                    </span>
                  )}
                  <span className="chat-header-tagline" aria-hidden="true">·</span>
                  <span className="chat-header-tagline">Repository-Grounded AI</span>
                </div>
              </div>
            </div>

            <button
              type="button"
              className="btn btn-secondary btn-xs"
              disabled={creating || sending}
              onClick={() => handleCreateNew()}
            >
              <Plus size={13} aria-hidden="true" />
              <span>New Chat</span>
            </button>
          </header>

          {/* Messages Scroll Area */}
          <div className="chat-stream">
            {loadingDetail ? (
              <div style={{ display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", height: "100%", color: "var(--text-muted)", gap: "0.55rem" }}>
                <Loader2 size={22} className="spin" aria-hidden="true" />
                <span style={{ fontSize: "0.84rem" }}>Loading conversation context...</span>
              </div>
            ) : detailError ? (
              <div className="chat-stream-inner">
                <div role="alert" className="chat-error-banner">
                  <div style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
                    <AlertCircle size={16} aria-hidden="true" />
                    <span>{detailError}</span>
                  </div>
                </div>
              </div>
            ) : !activeConversation || activeConversation.messages.length === 0 ? (
              /* Empty State with Suggested Prompts */
              <div className="chat-empty">
                <div className="chat-empty-icon" aria-hidden="true">
                  <Sparkles size={22} />
                </div>
                <h3>Ask RepoMind about your codebase</h3>
                <p>
                  {activeRepoLabel
                    ? `Investigate ${activeRepoLabel} with grounded technical explanations, execution paths, and line-level code citations.`
                    : "Query across all your connected repositories with grounded technical explanations and line-level code citations."}
                </p>

                <div className="chat-starter-label">Suggested questions</div>
                <div className="chat-starter-grid">
                  {starterPrompts.map((p, idx) => (
                    <button
                      key={idx}
                      type="button"
                      disabled={creating || sending}
                      className="chat-starter-btn"
                      onClick={() => {
                        if (!activeConversationId) {
                          handleCreateNew(p);
                        } else {
                          handleSendMessageToConv(activeConversationId, p);
                        }
                      }}
                    >
                      <span>{p}</span>
                      <ArrowRight size={14} color="var(--accent-primary-hover)" style={{ flexShrink: 0, marginTop: "2px" }} aria-hidden="true" />
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              /* Chronological Message Stream */
              <div className="chat-stream-inner">
                {activeConversation.messages.map((msg) => {
                  const isUser = msg.role === "user";
                  const meta = msg.message_metadata;
                  const citations: ChatCodeCitation[] = meta?.citations || [];
                  const evidenceSufficient = meta?.evidence_sufficient;
                  const isServiceError = Boolean(meta?.is_error);
                  const responseMode =
                    meta?.response_mode ||
                    (isServiceError
                      ? citations.length > 0
                        ? "retrieval_only"
                        : "provider_unavailable"
                      : evidenceSufficient
                      ? "ai_answer"
                      : "insufficient_evidence");
                  const missingAspects = meta?.missing_aspects || [];
                  const contradictions = meta?.contradictions || [];
                  const isCitationsCollapsed = Boolean(collapsedCitations[msg.id]);

                  const modeBadgeConfig: Record<
                    string,
                    { label: string; color: string; bg: string; border: string; tone: "normal" | "warning" | "danger" }
                  > = {
                    general_ai: {
                      label: "General AI",
                      color: "var(--info-text)",
                      bg: "var(--info-bg)",
                      border: "var(--info-border)",
                      tone: "normal",
                    },
                    ai_answer: {
                      label: "AI Grounded Answer",
                      color: "var(--success-text)",
                      bg: "var(--success-bg)",
                      border: "var(--success-border)",
                      tone: "normal",
                    },
                    hybrid_answer: {
                      label: citations.length > 0 ? "Hybrid · Repo Grounded" : "Hybrid · General + Repo Scope",
                      color: citations.length > 0 ? "var(--success-text)" : "var(--info-text)",
                      bg: citations.length > 0 ? "var(--success-bg)" : "var(--info-bg)",
                      border: citations.length > 0 ? "var(--success-border)" : "var(--info-border)",
                      tone: "normal",
                    },
                    partial_answer: {
                      label: "Partial Evidence",
                      color: "var(--warning-text)",
                      bg: "var(--warning-bg)",
                      border: "var(--warning-border)",
                      tone: "warning",
                    },
                    contradictory_evidence: {
                      label: "Conflicting Evidence",
                      color: "var(--warning-text)",
                      bg: "var(--warning-bg)",
                      border: "var(--warning-border)",
                      tone: "warning",
                    },
                    retrieval_only: {
                      label: "Code References Only",
                      color: "var(--warning-text)",
                      bg: "var(--warning-bg)",
                      border: "var(--warning-border)",
                      tone: "warning",
                    },
                    insufficient_evidence: {
                      label: "Insufficient Code Evidence",
                      color: "var(--text-secondary)",
                      bg: "#FAF6F4",
                      border: "var(--border-color)",
                      tone: "normal",
                    },
                    provider_unavailable: {
                      label: "AI Service Unavailable",
                      color: "var(--danger-text)",
                      bg: "var(--danger-bg)",
                      border: "var(--danger-border)",
                      tone: "danger",
                    },
                  };
                  const badge = !isUser ? modeBadgeConfig[responseMode] || modeBadgeConfig.ai_answer : null;
                  const toneClass =
                    badge?.tone === "danger"
                      ? "is-danger"
                      : badge?.tone === "warning"
                      ? "is-warning"
                      : "";

                  return (
                    <div
                      key={msg.id}
                      className={`chat-msg-row ${isUser ? "is-user" : "is-assistant"}`}
                    >
                      <div className="chat-msg-group">
                        <div className={`chat-avatar ${isUser ? "is-user" : "is-assistant"}`} aria-hidden="true">
                          {isUser ? <UserIcon size={14} /> : <Bot size={14} />}
                        </div>

                        {isUser ? (
                          <div className="chat-bubble-user">
                            <p style={{ margin: 0, whiteSpace: "pre-wrap" }}>{msg.content}</p>
                          </div>
                        ) : (
                          <div className={`chat-bubble-assistant ${toneClass}`}>
                            {badge && (responseMode !== "ai_answer" || meta?.model_used) && (
                              <div className="chat-assistant-meta">
                                <div className="chat-assistant-meta-left">
                                  {responseMode === "ai_answer" || responseMode === "hybrid_answer" || responseMode === "general_ai" ? (
                                    <span
                                      className="chat-mode-badge"
                                      style={{
                                        color: badge.color,
                                        backgroundColor: badge.bg,
                                        border: `1px solid ${badge.border}`,
                                      }}
                                    >
                                      {responseMode === "general_ai" ? (
                                        <Sparkles size={11} aria-hidden="true" />
                                      ) : (
                                        <CheckCircle2 size={11} aria-hidden="true" />
                                      )}
                                      <span>{responseMode === "ai_answer" ? "Grounded" : badge.label}</span>
                                    </span>
                                  ) : (
                                    <span
                                      className="chat-mode-badge"
                                      style={{
                                        color: badge.color,
                                        backgroundColor: badge.bg,
                                        border: `1px solid ${badge.border}`,
                                      }}
                                    >
                                      <AlertCircle size={11} aria-hidden="true" />
                                      <span>{badge.label}</span>
                                    </span>
                                  )}
                                </div>

                                {meta?.model_used && (
                                  <span className="chat-model-tag">
                                    {meta.provider_used ? `${meta.provider_used} · ` : ""}
                                    {meta.model_used}
                                  </span>
                                )}
                              </div>
                            )}

                            <MarkdownRenderer content={msg.content} />

                            {missingAspects.length > 0 && responseMode !== "insufficient_evidence" && (
                              <div className="chat-notice-inline">
                                <strong>Missing / unverified aspects:</strong>{" "}
                                {missingAspects.map((a) => a.replace(/_/g, " ")).join(", ")}
                              </div>
                            )}

                            {contradictions.length > 0 && (
                              <div className="chat-notice-inline">
                                {contradictions.join(" ")}
                              </div>
                            )}

                            {citations.length > 0 && (
                              <div className="chat-citations">
                                <button
                                  type="button"
                                  className="chat-citations-toggle"
                                  onClick={() => toggleCitations(msg.id)}
                                  aria-expanded={!isCitationsCollapsed}
                                >
                                  <span className="chat-citations-title">
                                    <Code2 size={12} aria-hidden="true" />
                                    <span>
                                      {responseMode === "retrieval_only"
                                        ? `Retrieved Code References (${citations.length})`
                                        : `Verified Code Citations (${citations.length})`}
                                    </span>
                                  </span>

                                  <span style={{ display: "inline-flex", alignItems: "center", gap: "0.45rem", fontSize: "0.7rem" }}>
                                    {responseMode === "ai_answer" && evidenceSufficient && (
                                      <span style={{ color: "var(--success-text)", display: "inline-flex", alignItems: "center", gap: "3px", fontWeight: 600 }}>
                                        <CheckCircle2 size={11} aria-hidden="true" /> Grounded
                                      </span>
                                    )}
                                    {responseMode === "partial_answer" && (
                                      <span style={{ color: "var(--warning-text)", display: "inline-flex", alignItems: "center", gap: "3px", fontWeight: 600 }}>
                                        <AlertCircle size={11} aria-hidden="true" /> Partial Coverage
                                      </span>
                                    )}
                                    {isCitationsCollapsed ? (
                                      <ChevronDown size={14} aria-hidden="true" />
                                    ) : (
                                      <ChevronUp size={14} aria-hidden="true" />
                                    )}
                                  </span>
                                </button>

                                {!isCitationsCollapsed && (
                                  <div className="chat-citations-list">
                                    {citations.map((cite, idx) => {
                                      const key = `${msg.id}_${idx}`;
                                      const isCopied = copiedSnippetIdx === key;

                                      return (
                                        <div key={idx} className="chat-citation-card">
                                          <div className="chat-citation-head">
                                            <span className="chat-citation-path">
                                              <FileCode size={12} aria-hidden="true" />
                                              {cite.repository_name && (
                                                <span className="chat-citation-repo">
                                                  [{cite.repository_name}]
                                                </span>
                                              )}
                                              <span>{cite.file_path}</span>
                                              <span className="chat-citation-lines">
                                                L{cite.start_line}-L{cite.end_line}
                                              </span>
                                            </span>

                                            <button
                                              type="button"
                                              className="btn btn-ghost btn-xs"
                                              onClick={() => copyCitation(cite.snippet, key)}
                                              aria-label={isCopied ? "Citation snippet copied" : `Copy snippet from ${cite.file_path}`}
                                              style={{ padding: "2px 7px", minHeight: "24px", fontSize: "0.7rem" }}
                                            >
                                              {isCopied ? (
                                                <Check size={11} color="var(--success-text)" aria-hidden="true" />
                                              ) : (
                                                <Copy size={11} aria-hidden="true" />
                                              )}
                                              <span>{isCopied ? "Copied" : "Copy"}</span>
                                            </button>
                                          </div>

                                          {cite.snippet && (
                                            <pre className="chat-citation-pre">{cite.snippet}</pre>
                                          )}
                                        </div>
                                      );
                                    })}
                                  </div>
                                )}
                              </div>
                            )}
                          </div>
                        )}
                      </div>

                      <span className="chat-msg-time">
                        {new Date(msg.created_at).toLocaleTimeString([], {
                          hour: "2-digit",
                          minute: "2-digit",
                        })}
                      </span>
                    </div>
                  );
                })}

                {sending && (
                  <div className="chat-msg-row is-assistant" aria-live="polite">
                    <div className="chat-msg-group">
                      <div className="chat-avatar is-assistant" aria-hidden="true">
                        <Bot size={14} />
                      </div>
                      <div className="chat-typing-bubble">
                        <span className="chat-typing-dots" aria-hidden="true">
                          <span />
                          <span />
                          <span />
                        </span>
                        <span>Analyzing repository code and grounding answer...</span>
                      </div>
                    </div>
                  </div>
                )}

                {sendError && (
                  <div role="alert" className="chat-error-banner">
                    <div style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
                      <AlertCircle size={15} aria-hidden="true" />
                      <span>{sendError}</span>
                    </div>
                    <button
                      type="button"
                      className="btn btn-secondary btn-xs"
                      onClick={() => {
                        if (activeConversationId) {
                          const lastUserMsg = [...(activeConversation?.messages || [])]
                            .reverse()
                            .find((m) => m.role === "user");
                          if (lastUserMsg) {
                            handleSendMessageToConv(activeConversationId, lastUserMsg.content);
                          }
                        }
                      }}
                    >
                      Retry
                    </button>
                  </div>
                )}

                <div ref={messagesEndRef} />
              </div>
            )}
          </div>

          {/* Input Composer */}
          <div className="chat-composer-wrap">
            <form onSubmit={handleSubmit} className="chat-composer-inner">
              <div className="chat-composer-box">
                <label htmlFor="chat-composer-input" className="chat-visually-hidden">
                  Ask a question about your codebase
                </label>
                <textarea
                  id="chat-composer-input"
                  ref={textareaRef}
                  rows={2}
                  value={inputQuery}
                  onChange={handleTextareaChange}
                  onKeyDown={handleKeyDown}
                  placeholder={
                    activeConversation?.repository_name
                      ? `Ask anything about ${activeConversation.repository_name}...`
                      : "Ask anything across your indexed repositories..."
                  }
                  disabled={creating || sending}
                  className="chat-composer-textarea"
                />

                <div className="chat-composer-footer">
                  <div className="chat-composer-hints">
                    <span className="chat-composer-scope-tag">
                      <FolderGit2 size={11} aria-hidden="true" />
                      <span>
                        {activeConversation?.repository_name ||
                          repositories.find((r) => r.id === filterRepoId)?.full_name ||
                          "All Repositories"}
                      </span>
                    </span>
                    <span className="chat-composer-kbd">
                      Enter to send · Shift+Enter for newline
                    </span>
                  </div>

                  <button
                    type="submit"
                    disabled={creating || sending || !inputQuery.trim()}
                    className="btn btn-primary btn-sm"
                    style={{ minHeight: "34px" }}
                  >
                    {sending ? (
                      <Loader2 size={14} className="spin" aria-hidden="true" />
                    ) : (
                      <Send size={14} aria-hidden="true" />
                    )}
                    <span>{sending ? "Sending" : "Send"}</span>
                  </button>
                </div>
              </div>
            </form>
          </div>
        </section>
      </div>
    </div>
  );
};
