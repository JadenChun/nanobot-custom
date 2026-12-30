import { LoaderCircle, WifiOff } from "lucide-react";
import { useTranslation } from "react-i18next";

import { isMobileRuntimeActive } from "@/lib/mobile-runtime";
import type { ConnectionStatus } from "@/lib/types";

export function MobileConnectionNotice({
  status,
  onRetry,
}: {
  status: ConnectionStatus;
  onRetry?: () => void;
}) {
  const { t } = useTranslation();
  if (!isMobileRuntimeActive()) return null;
  if (status === "open" || status === "idle") return null;
  const pending = status === "connecting" || status === "reconnecting";
  return (
    <div
      role="status"
      aria-live="polite"
      className="pointer-events-none fixed inset-x-0 top-0 z-50 flex justify-center px-3 pt-[calc(env(safe-area-inset-top,0px)+0.5rem)]"
    >
      <div className="flex max-w-full items-center gap-2 rounded-full border bg-background/95 px-3 py-1.5 text-xs font-medium shadow-sm">
        {pending ? (
          <LoaderCircle aria-hidden className="size-4 shrink-0 text-muted-foreground motion-safe:animate-spin" />
        ) : (
          <WifiOff aria-hidden className="size-4 shrink-0 text-amber-700 dark:text-amber-300" />
        )}
        <span className="min-w-0 [overflow-wrap:anywhere]">{t(`connection.${status}`)}</span>
        {!pending && onRetry ? (
          <button
            type="button"
            className="pointer-events-auto -my-1.5 -mr-2 min-h-11 min-w-11 shrink-0 rounded-full px-3 font-semibold text-primary active:bg-muted focus-visible:ring-2 focus-visible:ring-ring"
            onClick={onRetry}
          >
            {t("common.retry", { defaultValue: "Retry" })}
          </button>
        ) : null}
      </div>
    </div>
  );
}
