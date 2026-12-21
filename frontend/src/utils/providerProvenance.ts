import type { IssueAnalysis } from "../types";

export interface ArtifactProviderBadge {
  key: "diagnosis" | "solution" | "patch";
  label: string;
  provider: string;
  model?: string | null;
  isFallback: boolean;
}

export interface FallbackBadgeInfo {
  label: string;
  title: string;
  isExternal: boolean;
}

/**
 * Normalizes internal engine identifiers into clean, user-facing labels
 * without exposing vendor-specific or implementation keywords.
 */
export function sanitizeEngineLabel(raw?: string | null): string {
  if (!raw) return "AI Engine";
  const lower = raw.toLowerCase().trim();
  if (lower === "mixed") return "Hybrid Engine";
  if (lower.includes("ollama")) return "Local Engine";
  if (lower.includes("gemini")) return "Cloud Engine";
  if (lower.includes("deterministic") || lower.includes("rule")) return "Static Engine";
  return "AI Engine";
}

export function formatProviderSummary(
  analysis: Pick<IssueAnalysis, "llm_provider" | "llm_model" | "provider_info">
): string | null {
  if (!analysis.llm_provider) {
    return null;
  }
  const providersUsed = analysis.provider_info?.summary?.providers_used;
  if (analysis.llm_provider === "mixed" && providersUsed && providersUsed.length > 0) {
    const cleanLabels = Array.from(new Set(providersUsed.map((p) => sanitizeEngineLabel(p))));
    return `Hybrid (${cleanLabels.join(" + ")})`;
  }
  return sanitizeEngineLabel(analysis.llm_provider);
}

export function getFallbackBadgeInfo(
  analysis: Pick<
    IssueAnalysis,
    "llm_provider" | "provider_failover" | "fallback_used" | "execution_status" | "provider_info"
  >
): FallbackBadgeInfo | null {
  const failover = Boolean(analysis.provider_failover || analysis.provider_info?.summary?.provider_failover);
  const fallbackUsed = Boolean(analysis.fallback_used || analysis.provider_info?.summary?.fallback_used);
  if (!failover && !fallbackUsed) {
    return null;
  }

  if (failover) {
    return {
      label: "Secondary Engine",
      title: "Automatic failover completed one or more analysis stages.",
      isExternal: false,
    };
  }

  return {
    label: analysis.execution_status === "partial_fallback" ? "Partial Static Assist" : "Static Assist",
    title: "One or more workflow stages used automated static code heuristics.",
    isExternal: false,
  };
}

export function getArtifactProviderBadges(
  analysis: Pick<IssueAnalysis, "provider_info">
): ArtifactProviderBadge[] {
  const artifactProviders = analysis.provider_info?.summary?.artifact_providers;
  if (!artifactProviders) {
    return [];
  }

  const ordered: Array<{ key: "diagnosis" | "solution" | "patch"; label: string }> = [
    { key: "diagnosis", label: "Diagnosis" },
    { key: "solution", label: "Solution" },
    { key: "patch", label: "Patch" },
  ];

  const badges: ArtifactProviderBadge[] = [];
  for (const item of ordered) {
    const entry = artifactProviders[item.key];
    if (entry?.provider) {
      badges.push({
        key: item.key,
        label: item.label,
        provider: sanitizeEngineLabel(entry.provider),
        model: entry.model,
        isFallback: Boolean(entry.provider_failover || entry.fallback_used),
      });
    }
  }
  return badges;
}
