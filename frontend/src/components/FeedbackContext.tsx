import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import { AlertCircle, CheckCircle2, X } from "lucide-react";
import { ConfirmDialog } from "./ConfirmDialog";

export interface ConfirmOptions {
  title: string;
  message: string;
  confirmLabel?: string;
  cancelLabel?: string;
  variant?: "danger" | "default";
}

export interface FeedbackContextValue {
  notify: (type: "success" | "error", message: string) => void;
  confirm: (options: ConfirmOptions) => Promise<boolean>;
}

const FeedbackContext = createContext<FeedbackContextValue | null>(null);

export interface FeedbackProviderProps {
  children: React.ReactNode;
  onNotify?: (type: "success" | "error", message: string) => void;
}

export const FeedbackProvider: React.FC<FeedbackProviderProps> = ({ children, onNotify }) => {
  const [toast, setToast] = useState<{ id: number; type: "success" | "error"; message: string } | null>(null);
  const [liveMessage, setLiveMessage] = useState<{ type: "success" | "error"; message: string } | null>(null);
  const [paused, setPaused] = useState(false);

  const [pendingConfirm, setPendingConfirm] = useState<{
    options: ConfirmOptions;
    resolve: (accepted: boolean) => void;
  } | null>(null);

  const timerRef = useRef<number | null>(null);
  const toastIdRef = useRef(0);

  const clearTimer = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const dismissToast = useCallback(() => {
    clearTimer();
    setToast(null);
  }, [clearTimer]);

  const scheduleAutoDismiss = useCallback(
    (id: number) => {
      clearTimer();
      timerRef.current = window.setTimeout(() => {
        setToast((curr) => (curr?.id === id ? null : curr));
      }, 4500);
    },
    [clearTimer]
  );

  useEffect(() => {
    if (!toast) return;
    if (paused) {
      clearTimer();
    } else {
      scheduleAutoDismiss(toast.id);
    }
  }, [toast, paused, clearTimer, scheduleAutoDismiss]);

  useEffect(() => () => clearTimer(), [clearTimer]);

  const notify = useCallback(
    (type: "success" | "error", message: string) => {
      const id = ++toastIdRef.current;
      setToast({ id, type, message });
      setLiveMessage({ type, message });
      onNotify?.(type, message);
      if (!paused) {
        scheduleAutoDismiss(id);
      }
    },
    [onNotify, paused, scheduleAutoDismiss]
  );

  const confirm = useCallback((options: ConfirmOptions): Promise<boolean> => {
    return new Promise<boolean>((resolve) => {
      setPendingConfirm((prev) => {
        if (prev) {
          prev.resolve(false);
        }
        return { options, resolve };
      });
    });
  }, []);

  const handleConfirmChoice = useCallback((accepted: boolean) => {
    setPendingConfirm((prev) => {
      if (prev) {
        prev.resolve(accepted);
      }
      return null;
    });
  }, []);

  return (
    <FeedbackContext.Provider value={{ notify, confirm }}>
      {children}

      {/* Pre-mounted accessible live region for screen reader announcements */}
      <p className="visually-hidden" id="repomind-live-context">
        Screen reader status notifications
      </p>
      <div
        className="visually-hidden"
        aria-live={liveMessage?.type === "error" ? "assertive" : "polite"}
        aria-describedby="repomind-live-context"
      >
        {liveMessage?.message ?? ""}
      </div>

      {/* Persistent toast container */}
      <div role="region" aria-label="Notifications" className="toast-region">
        {toast && (
          <div
            className={`alert ${toast.type === "success" ? "alert-success" : "alert-danger"} toast-card`}
            onMouseEnter={() => setPaused(true)}
            onMouseLeave={() => setPaused(false)}
            onFocus={() => setPaused(true)}
            onBlur={(e) => {
              if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
                setPaused(false);
              }
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: "0.6rem" }}>
              {toast.type === "success" ? (
                <CheckCircle2 size={18} style={{ flexShrink: 0 }} aria-hidden="true" />
              ) : (
                <AlertCircle size={18} style={{ flexShrink: 0 }} aria-hidden="true" />
              )}
              <span style={{ fontSize: "0.84rem", fontWeight: 600 }}>{toast.message}</span>
            </div>
            <button
              type="button"
              onClick={dismissToast}
              className="toast-close-btn"
              aria-label="Dismiss notification"
            >
              <X size={14} aria-hidden="true" />
            </button>
          </div>
        )}
      </div>

      <ConfirmDialog
        isOpen={Boolean(pendingConfirm)}
        title={pendingConfirm?.options.title || "Confirm Action"}
        message={pendingConfirm?.options.message || ""}
        confirmLabel={pendingConfirm?.options.confirmLabel}
        cancelLabel={pendingConfirm?.options.cancelLabel}
        variant={pendingConfirm?.options.variant || "danger"}
        onConfirm={() => handleConfirmChoice(true)}
        onCancel={() => handleConfirmChoice(false)}
      />
    </FeedbackContext.Provider>
  );
};

export function useFeedback(): FeedbackContextValue {
  const ctx = useContext(FeedbackContext);
  if (ctx) return ctx;
  // Safe fallback when a child component is rendered in isolation without FeedbackProvider
  return {
    notify: () => undefined,
    confirm: async () => true,
  };
}
