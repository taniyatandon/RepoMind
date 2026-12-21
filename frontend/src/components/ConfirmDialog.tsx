import React, { useEffect, useId, useRef } from "react";
import { AlertTriangle, HelpCircle, X } from "lucide-react";

export interface ConfirmDialogProps {
  isOpen: boolean;
  title: string;
  message: string;
  confirmLabel?: string;
  cancelLabel?: string;
  variant?: "danger" | "default";
  onConfirm: () => void;
  onCancel: () => void;
}

export const ConfirmDialog: React.FC<ConfirmDialogProps> = ({
  isOpen,
  title,
  message,
  confirmLabel = "Confirm",
  cancelLabel = "Cancel",
  variant = "danger",
  onConfirm,
  onCancel,
}) => {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const resolvedRef = useRef(false);
  const titleId = useId();
  const descId = useId();

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (isOpen) {
      resolvedRef.current = false;
      dialog.returnValue = "";
      if (typeof dialog.showModal === "function") {
        if (!dialog.open) {
          dialog.showModal();
        }
      } else {
        dialog.setAttribute("open", "");
      }
    } else if (dialog.open) {
      if (typeof dialog.close === "function") {
        dialog.close();
      } else {
        dialog.removeAttribute("open");
      }
    }
  }, [isOpen]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    const handleNativeClose = () => {
      const value = dialog.returnValue;
      dialog.returnValue = "";
      if (resolvedRef.current) return;
      resolvedRef.current = true;
      if (value === "confirm") {
        onConfirm();
      } else {
        onCancel();
      }
    };

    const handleNativeCancel = () => {
      dialog.returnValue = "";
    };

    dialog.addEventListener("close", handleNativeClose);
    dialog.addEventListener("cancel", handleNativeCancel);
    return () => {
      dialog.removeEventListener("close", handleNativeClose);
      dialog.removeEventListener("cancel", handleNativeCancel);
    };
  }, [onConfirm, onCancel]);

  const triggerChoice = (choice: "confirm" | "cancel") => {
    const dialog = dialogRef.current;
    if (dialog) {
      dialog.returnValue = choice;
      if (typeof dialog.close === "function" && dialog.open) {
        dialog.close(choice);
        return;
      }
      dialog.removeAttribute("open");
      dialog.returnValue = "";
    }
    if (!resolvedRef.current) {
      resolvedRef.current = true;
      if (choice === "confirm") {
        onConfirm();
      } else {
        onCancel();
      }
    }
  };

  return (
    <dialog
      ref={dialogRef}
      className="confirm-dialog"
      aria-labelledby={titleId}
      aria-describedby={descId}
      {...({ closedby: "closerequest" } as Record<string, unknown>)}
    >
      <div
        className="modal-content"
        style={{
          maxWidth: "440px",
          padding: "1.6rem",
          margin: 0,
        }}
      >
        <div
          style={{
            display: "flex",
            alignItems: "flex-start",
            justifyContent: "space-between",
            gap: "0.75rem",
            marginBottom: "0.9rem",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: "0.65rem" }}>
            <div
              style={{
                width: "36px",
                height: "36px",
                borderRadius: "10px",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                flexShrink: 0,
                backgroundColor: variant === "danger" ? "var(--danger-bg)" : "var(--accent-soft)",
                color: variant === "danger" ? "var(--danger-text)" : "#9A5F0D",
                border:
                  variant === "danger"
                    ? "1px solid var(--danger-border)"
                    : "1px solid rgba(225, 155, 56, 0.35)",
              }}
              aria-hidden="true"
            >
              {variant === "danger" ? <AlertTriangle size={18} /> : <HelpCircle size={18} />}
            </div>
            <h1 id={titleId} className="modal-title" style={{ fontSize: "1.08rem", margin: 0 }}>
              {title}
            </h1>
          </div>

          <button
            type="button"
            className="close-btn"
            onClick={() => triggerChoice("cancel")}
            aria-label="Close confirmation dialog"
          >
            <X size={16} />
          </button>
        </div>

        <p
          id={descId}
          style={{
            margin: "0 0 1.4rem 0",
            fontSize: "0.88rem",
            lineHeight: 1.55,
            color: "var(--text-secondary)",
          }}
        >
          {message}
        </p>

        <div
          style={{
            display: "flex",
            justifyContent: "flex-end",
            gap: "0.65rem",
            flexWrap: "wrap",
          }}
        >
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            autoFocus={variant === "danger"}
            onClick={() => triggerChoice("cancel")}
          >
            {cancelLabel}
          </button>
          <button
            type="button"
            className={variant === "danger" ? "btn btn-danger btn-sm" : "btn btn-primary btn-sm"}
            autoFocus={variant !== "danger"}
            onClick={() => triggerChoice("confirm")}
          >
            {confirmLabel}
          </button>
        </div>
      </div>
    </dialog>
  );
};
