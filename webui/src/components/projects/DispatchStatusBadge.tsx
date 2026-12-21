import { useRef, useState } from "react";
import { formatHeldReason } from "./project-reasons";
import { useTranslation } from "react-i18next";
import {
  createProjectOperationId,
  withdrawProjectDispatch,
  type WebUIMutationTransport,
} from "@/lib/api";
import type {
  DispatchStatusPayload,
  SessionAssignmentRowPayload,
  WithdrawDispatchRequest,
  WithdrawDispatchResponse,
} from "@/lib/projects-types";

// An unconfirmed attempt is closed only by the owner's explicit "not sent" choice.
type WithdrawRequest = WithdrawDispatchRequest & { acknowledge_uncertain?: boolean };

export function collectDispatches(
  sessions: SessionAssignmentRowPayload[],
  active: DispatchStatusPayload[] = [],
) {
  const rows = sessions.flatMap(row => row.active_dispatches ?? []);
  return [...new Map([...rows, ...active].map(item => [item.action_id, item])).values()];
}

export const dispatchButton = "touch-target inline-flex min-h-11 min-w-11 sm:min-h-8 sm:min-w-0 items-center justify-center rounded-md border border-border/80 bg-background/70 px-2.5 text-xs font-medium text-foreground transition-colors hover:bg-accent/50 disabled:opacity-50";

export function dispatchStatusLabel(
  item: DispatchStatusPayload,
  t: ReturnType<typeof useTranslation>["t"],
) {
  if (item.delivery_label === "Stopping") return t("projects.dispatch.stopping");
  switch (item.status) {
    case "pending_claim":
    case "claimed":
      return t("projects.dispatch.pending");
    case "queued":
      return item.receipt?.receipt_id?.trim()
        ? t("projects.dispatch.queued", { after: item.delivery_label.startsWith("Queued after")
          ? item.delivery_label.slice("Queued after".length) || "…" : "…" })
        : t("projects.dispatch.unconfirmed");
    case "authorized":
      return item.mode === "start" ? t("projects.dispatch.authorized") : t("projects.dispatch.pending");
    case "consumed":
      return item.mode === "steer" ? t("projects.dispatch.applied") : t("projects.dispatch.consumed");
    case "held":
      return formatHeldReason(item.hold_reason, t);
    case "withdrawn":
      return item.delivery_label === "Marked not sent"
        ? t("projects.dispatch.marked_not_sent", { defaultValue: "Marked not sent" })
        : t("projects.dispatch.withdrawn");
    case "rejected": return t("projects.dispatch.rejected");
    case "unconfirmed": return t(item.hold_reason === "receipt_mismatch"
      ? "projects.dispatch.receipt_mismatch" : "projects.dispatch.unconfirmed");
  }
}

interface BadgeProps {
  dispatch: DispatchStatusPayload;
  transport?: WebUIMutationTransport | null;
  isStale?: boolean;
  onRefresh?: () => void;
}

export function DispatchStatusBadge(props: BadgeProps) {
  const { action_id, status, delivery_label } = props.dispatch;
  // Replace transient withdrawal feedback when a newer projection arrives.
  return <Delivery key={JSON.stringify([action_id, status, delivery_label])} {...props} />;
}

function Delivery({ dispatch, transport, isStale, onRefresh }: BadgeProps) {
  const { t } = useTranslation();
  const [result, setResult] = useState<WithdrawDispatchResponse>();
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState(false);
  const operation = useRef<string | null>(null);
  const item = result ? { ...dispatch, status: result.status, delivery_label: result.delivery_label } : dispatch;
  // Unconfirmed may have been received; held and queued provably never ran.
  const markNotSent = item.status === "unconfirmed";
  const actionable = item.delivery_label !== "Stopping" && !result?.reconciliation_requested
    && (markNotSent || ["queued", "held", "pending_claim", "claimed"].includes(item.status));

  async function withdraw() {
    if (!transport || isStale || busy || !actionable) return;
    setBusy(true);
    setFailed(false);
    operation.current ??= createProjectOperationId();
    try {
      const request: WithdrawRequest = {
        operation_id: operation.current,
        action_id: dispatch.action_id,
        project_id: dispatch.project_id,
        ...(markNotSent ? { acknowledge_uncertain: true } : {}),
      };
      const response = await withdrawProjectDispatch(transport, request);
      setResult(response);
      operation.current = null;
    } catch {
      setFailed(true);
      return;
    } finally {
      setBusy(false);
    }
    onRefresh?.();
  }

  return (
    <div className="flex min-w-0 flex-wrap items-center gap-2 rounded-lg border border-border px-3 py-2 text-xs [overflow-wrap:anywhere]">
      <div className="min-w-0 flex-1 basis-40" role="status">
        <p>{item.destination_label} · {item.model_label}</p>
        <p className="font-medium">{dispatchStatusLabel(item, t)}</p>
        {item.overlap_warning && <p>{item.overlap_warning}</p>}
        {result?.withdrawn_before_claim && <p>{t("projects.dispatch.before")}</p>}
        {transport && actionable && markNotSent && (
          <p>{t("projects.dispatch.mark_not_sent_hint", {
            defaultValue: "Delivery could not be confirmed. Marking it as not sent frees this session. It will not be resent.",
          })}</p>
        )}
        {result?.reconciliation_requested && result.status !== "withdrawn"
          && <p>{t("projects.dispatch.requested")}</p>}
        {failed && <p role="alert">{t("projects.dispatch.failed")}</p>}
      </div>
      {transport && actionable && (
        <button type="button" className={dispatchButton} disabled={isStale || busy} onClick={withdraw}>
          {markNotSent
            ? t("projects.dispatch.mark_not_sent", { defaultValue: "Mark as not sent" })
            : t("projects.dispatch.withdraw")}
        </button>
      )}
    </div>
  );
}
