import { AlertTriangle, X } from "lucide-react";
import type { TFunction } from "i18next";
import { useTranslation } from "react-i18next";

import { Button } from "@/components/ui/button";
import { resolveModelRequestFailureCopy } from "@/lib/model-request-failure";
import { cn } from "@/lib/utils";
import { messageDeliveryErrorKind, type StreamError } from "@/lib/kohaku-client";

interface StreamErrorNoticeProps {
  error: StreamError;
  onDismiss: () => void;
}

/**
 * Fallback banner for transport-level faults that cannot be attached to a
 * visible failed message. ``role="alert"`` + ``aria-live="assertive"``
 * ensures screen readers announce the failure.
 */
export function StreamErrorNotice({ error, onDismiss }: StreamErrorNoticeProps) {
  const { t } = useTranslation();

  const { title, body } = resolveCopy(error, t);

  return (
    <div
      role="alert"
      aria-live="assertive"
      className={cn(
        "mb-2 flex items-start gap-2 rounded-lg border border-destructive/30",
        "bg-destructive/10 px-3 py-2 text-[12px] leading-5 text-destructive",
        "animate-in fade-in-0 slide-in-from-bottom-1",
      )}
    >
      <AlertTriangle
        className="mt-0.5 h-4 w-4 shrink-0"
        aria-hidden
      />
      <div className="min-w-0 flex-1 max-h-[25dvh] overflow-y-auto [overflow-wrap:anywhere]">
        <p className="font-medium">{title}</p>
        <p className="mt-0.5 text-destructive/80">{body}</p>
      </div>
      <Button
        variant="ghost"
        size="icon"
        onClick={onDismiss}
        aria-label={t("common.dismiss")}
        className="h-6 w-6 shrink-0 text-destructive hover:bg-destructive/15 hover:text-destructive"
      >
        <X className="h-3.5 w-3.5" />
      </Button>
    </div>
  );
}

function resolveCopy(
  error: StreamError,
  t: TFunction,
): { title: string; body: string } {
  switch (error.kind) {
    case "message_too_big":
      return {
        title: t("errors.messageTooBig.title"),
        body: t("errors.messageTooBig.body"),
      };
    case "workspace_scope_rejected":
      return {
        title: t("errors.workspaceScopeRejected.title"),
        body: t("errors.workspaceScopeRejected.body"),
      };
    case "turn_rejected": {
      const isApprovalRejection =
        error.reason === "approval_stale"
        || error.reason === "invalid_approval_decision"
        || error.reason === "approval_source_unavailable";
      const key = messageDeliveryErrorKind(error) === "session_recovery_required"
        ? "errors.sessionRecoveryRequired"
        : isApprovalRejection
          ? "errors.approvalRejected"
          : "errors.turnRejected";
      return {
        title: t(`${key}.title`),
        body: t(`${key}.body`),
      };
    }
    case "admission_unknown":
      return {
        title: t("message.delivery.awaitingConfirmation"),
        body: t("message.delivery.unconfirmedBody"),
      };
    case "connection_closed":
      return {
        title: t("errors.connectionClosed.title"),
        body: t("errors.connectionClosed.body"),
      };
    case "session_recovery_required":
      return {
        title: t("errors.sessionRecoveryRequired.title"),
        body: t("errors.sessionRecoveryRequired.body"),
      };
    case "model_request_failed":
      return resolveModelRequestFailureCopy(error, t);
    default: {
      // Exhaustiveness guard: if a new StreamError kind is added, TS will
      // complain here until we add a corresponding i18n branch.
      const _exhaustive: never = error;
      return { title: String(_exhaustive), body: "" };
    }
  }
}
