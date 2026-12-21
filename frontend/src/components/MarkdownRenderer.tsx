import React, { createContext, useContext, useState } from "react";
import Markdown, { Components, UrlTransform } from "react-markdown";
import remarkGfm from "remark-gfm";
import { Check, Copy } from "lucide-react";

const InPreContext = createContext<boolean>(false);

/**
 * Allows only safe http(s), mailto, and relative/hash URLs.
 * Any unsafe scheme (javascript:, data:, vbscript:, file:, etc.) returns "" so it cannot be rendered as a link.
 */
export function safeUrlTransform(url: string): string {
  const trimmed = (url || "").trim();
  if (!trimmed) return "";

  // Allow pure hash anchors or root-relative paths
  if (trimmed.startsWith("#") || (trimmed.startsWith("/") && !trimmed.startsWith("//"))) {
    return trimmed;
  }

  // Reject protocol-relative // URLs or control characters
  if (trimmed.startsWith("//") || /[\u0000-\u001f\u007f]/.test(trimmed)) {
    return "";
  }

  const schemeMatch = trimmed.match(/^([a-zA-Z][a-zA-Z0-9+.-]*):/);
  if (!schemeMatch) {
    // Relative path without explicit scheme
    return trimmed;
  }

  const scheme = schemeMatch[1].toLowerCase();
  if (scheme === "http" || scheme === "https" || scheme === "mailto") {
    return trimmed;
  }

  return "";
}

function extractTextFromNode(node: React.ReactNode): string {
  if (node == null || typeof node === "boolean") return "";
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(extractTextFromNode).join("");
  if (React.isValidElement<{ children?: React.ReactNode }>(node)) {
    return extractTextFromNode(node.props.children);
  }
  return "";
}

interface FencedCodeBlockProps {
  children: React.ReactNode;
}

const FencedCodeBlock: React.FC<FencedCodeBlockProps> = ({ children }) => {
  const [copied, setCopied] = useState(false);

  let language = "";
  if (React.isValidElement<{ className?: string }>(children)) {
    const cls = children.props.className || "";
    const langMatch = cls.match(/language-([\w-]+)/);
    if (langMatch) {
      language = langMatch[1];
    }
  }

  const rawCode = extractTextFromNode(children).replace(/\n$/, "");

  const handleCopy = () => {
    if (!rawCode) return;
    navigator.clipboard?.writeText(rawCode).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    }).catch(() => {
      // Ignore clipboard failures in restricted browser contexts
    });
  };

  return (
    <div className="repomind-md-codewrap">
      <div className="repomind-md-codebar">
        <span style={{ textTransform: "lowercase" }}>{language || "code"}</span>
        <button
          type="button"
          onClick={handleCopy}
          aria-label={copied ? "Code copied" : "Copy code snippet"}
          className="repomind-md-copybtn"
          style={{
            color: copied ? "#6EE7B7" : "#E8DCD7",
          }}
        >
          {copied ? <Check size={11} aria-hidden="true" /> : <Copy size={11} aria-hidden="true" />}
          <span>{copied ? "Copied" : "Copy"}</span>
        </button>
      </div>
      <pre
        style={{
          margin: 0,
          padding: "0.7rem 0.85rem",
          overflowX: "auto",
          fontSize: "0.785rem",
          lineHeight: 1.55,
          fontFamily: "var(--font-mono)",
          color: "#F5ECE9",
          backgroundColor: "#231916",
        }}
      >
        <InPreContext.Provider value={true}>{children}</InPreContext.Provider>
      </pre>
    </div>
  );
};

const CodeElement: React.FC<React.HTMLAttributes<HTMLElement>> = ({ children, ...props }) => {
  const inPre = useContext(InPreContext);
  if (inPre) {
    return (
      <code
        {...props}
        style={{
          fontFamily: "var(--font-mono)",
          fontSize: "inherit",
          color: "inherit",
          backgroundColor: "transparent",
          padding: 0,
        }}
      >
        {children}
      </code>
    );
  }
  return (
    <code
      {...props}
      style={{
        fontFamily: "var(--font-mono)",
        fontSize: "0.82em",
        backgroundColor: "rgba(42, 28, 23, 0.07)",
        border: "1px solid var(--border-subtle)",
        color: "var(--text-primary)",
        padding: "0.08rem 0.35rem",
        borderRadius: "4px",
        wordBreak: "break-word",
      }}
    >
      {children}
    </code>
  );
};

const markdownComponents: Components = {
  pre: ({ children }) => <FencedCodeBlock>{children}</FencedCodeBlock>,
  code: ({ children, className }) => <CodeElement className={className}>{children}</CodeElement>,
  h1: ({ children }) => (
    <h1 style={{ fontSize: "1.12rem", fontWeight: 700, margin: "0.85rem 0 0.4rem", color: "var(--text-primary)", lineHeight: 1.35 }}>
      {children}
    </h1>
  ),
  h2: ({ children }) => (
    <h2 style={{ fontSize: "1.02rem", fontWeight: 700, margin: "0.8rem 0 0.35rem", color: "var(--text-primary)", lineHeight: 1.35 }}>
      {children}
    </h2>
  ),
  h3: ({ children }) => (
    <h3 style={{ fontSize: "0.94rem", fontWeight: 700, margin: "0.7rem 0 0.3rem", color: "var(--text-primary)", lineHeight: 1.35 }}>
      {children}
    </h3>
  ),
  h4: ({ children }) => (
    <h4 style={{ fontSize: "0.88rem", fontWeight: 700, margin: "0.6rem 0 0.25rem", color: "var(--text-primary)" }}>
      {children}
    </h4>
  ),
  h5: ({ children }) => (
    <h5 style={{ fontSize: "0.84rem", fontWeight: 600, margin: "0.5rem 0 0.2rem", color: "var(--text-primary)" }}>
      {children}
    </h5>
  ),
  h6: ({ children }) => (
    <h6 style={{ fontSize: "0.8rem", fontWeight: 600, margin: "0.5rem 0 0.2rem", color: "var(--text-muted)" }}>
      {children}
    </h6>
  ),
  p: ({ children }) => (
    <p style={{ margin: "0.45rem 0", lineHeight: 1.6 }}>{children}</p>
  ),
  ul: ({ children }) => (
    <ul style={{ margin: "0.45rem 0", paddingLeft: "1.35rem", listStyleType: "disc" }}>{children}</ul>
  ),
  ol: ({ children }) => (
    <ol style={{ margin: "0.45rem 0", paddingLeft: "1.35rem", listStyleType: "decimal" }}>{children}</ol>
  ),
  li: ({ children }) => (
    <li style={{ margin: "0.22rem 0", lineHeight: 1.55 }}>{children}</li>
  ),
  blockquote: ({ children }) => (
    <blockquote
      style={{
        margin: "0.6rem 0",
        padding: "0.45rem 0.75rem",
        borderLeft: "3px solid var(--accent-primary)",
        backgroundColor: "var(--bg-primary)",
        borderRadius: "0 4px 4px 0",
        color: "var(--text-secondary)",
        fontSize: "0.84rem",
      }}
    >
      {children}
    </blockquote>
  ),
  hr: () => (
    <hr style={{ border: "none", borderTop: "1px solid var(--border-color)", margin: "0.75rem 0" }} />
  ),
  a: ({ href, children }) => {
    const safeHref = safeUrlTransform(href || "");
    if (!safeHref) {
      return <span style={{ color: "var(--text-secondary)" }}>{children}</span>;
    }
    const isExternal = safeHref.startsWith("http://") || safeHref.startsWith("https://");
    return (
      <a
        href={safeHref}
        target={isExternal ? "_blank" : undefined}
        rel={isExternal ? "noopener noreferrer" : undefined}
        style={{
          color: "var(--accent-primary-hover)",
          textDecoration: "underline",
          textUnderlineOffset: "2px",
          fontWeight: 500,
        }}
      >
        {children}
      </a>
    );
  },
  table: ({ children }) => (
    <div style={{ overflowX: "auto", margin: "0.7rem 0", borderRadius: "8px", border: "1px solid var(--border-color)" }}>
      <table
        className="repomind-md-table"
        style={{
          width: "100%",
          borderCollapse: "collapse",
          fontSize: "0.81rem",
        }}
      >
        {children}
      </table>
    </div>
  ),
  th: ({ children }) => (
    <th
      scope="col"
      style={{
        textAlign: "left",
        padding: "0.48rem 0.7rem",
        backgroundColor: "var(--bg-primary)",
        borderBottom: "1px solid var(--border-color)",
        borderRight: "1px solid var(--border-subtle)",
        fontWeight: 600,
        color: "var(--text-primary)",
      }}
    >
      {children}
    </th>
  ),
  td: ({ children }) => (
    <td
      style={{
        padding: "0.42rem 0.7rem",
        borderBottom: "1px solid var(--border-subtle)",
        borderRight: "1px solid var(--border-subtle)",
        color: "var(--text-secondary)",
        verticalAlign: "top",
      }}
    >
      {children}
    </td>
  ),
};

interface MarkdownRendererProps {
  content: string;
}

export const MarkdownRenderer: React.FC<MarkdownRendererProps> = ({ content }) => {
  const urlTransform: UrlTransform = (url) => safeUrlTransform(url);

  return (
    <div className="repomind-markdown" style={{ minWidth: 0, overflowWrap: "anywhere" }}>
      <Markdown
        remarkPlugins={[remarkGfm]}
        skipHtml={true}
        urlTransform={urlTransform}
        components={markdownComponents}
      >
        {content}
      </Markdown>
    </div>
  );
};
