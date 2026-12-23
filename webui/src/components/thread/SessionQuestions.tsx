import { useCallback, useEffect, useRef, useState } from "react";
import { CircleHelp } from "lucide-react";
import { useTranslation } from "react-i18next";
import { fetchSessionQuestions, type SessionQuestion, type WebUIMutationTransport } from "@/lib/api";
import { SessionQuestionCard } from "./SessionQuestionCard";

export function SessionQuestions({
  transport,
  getToken,
  sessionKey,
  titleFor,
  connected,
  variant = "banner",
}: {
  transport: WebUIMutationTransport;
  getToken: () => string;
  sessionKey: string | null;
  titleFor: (key: string) => string;
  connected: boolean;
  variant?: "banner" | "dock";
}) {
  const { t } = useTranslation();
  const [items, setItems] = useState<SessionQuestion[]>([]);
  const [failed, setFailed] = useState(false);
  const version = useRef(0);
  const refresh = useCallback(async () => {
    if (!connected || document.hidden) return;
    const read = ++version.current;
    try {
      const data = await fetchSessionQuestions(getToken());
      if (read === version.current) {
        setItems(data.items);
        setFailed(false);
      }
    } catch {
      if (read === version.current) setFailed(true);
    }
  }, [connected, getToken]);

  useEffect(() => {
    void refresh();
    window.addEventListener("questions-invalidated", refresh);
    window.addEventListener("focus", refresh);
    document.addEventListener("visibilitychange", refresh);
    return () => {
      version.current++;
      window.removeEventListener("questions-invalidated", refresh);
      window.removeEventListener("focus", refresh);
      document.removeEventListener("visibilitychange", refresh);
    };
  }, [refresh]);

  const visible = items.filter(item => sessionKey === null || item.session_key === sessionKey);
  if (!visible.length && !failed) return null;

  const renderCard = (item: SessionQuestion) => (
    <fieldset className="min-w-0" disabled={!connected}>
      <SessionQuestionCard request={item} onReply={async answers => {
        try {
          await transport.requestMutation("questions.reply", {
            request_id: item.request_id, session_key: item.session_key, answers,
          });
          version.current++;
          setItems(prev => prev.filter(row => row.request_id !== item.request_id));
        } finally {
          void refresh();
        }
      }} />
    </fieldset>
  );

  if (variant === "dock") {
    return (
      <div className="space-y-2" data-testid="session-questions-dock">
        {failed && (
          <div className="mx-0 mb-2 rounded-xl border bg-card p-3.5 text-sm sm:mx-4 sm:p-4">
            <button type="button" className="underline" onClick={refresh}>
              {t("sessionQuestion.retry", { defaultValue: "Could not load questions. Retry" })}
            </button>
          </div>
        )}
        {visible.map(item => (
          <section
            key={item.request_id}
            aria-label={t("sessionQuestion.waiting", { defaultValue: "Waiting for your input" })}
            className="mx-0 mb-2 max-h-[45dvh] min-w-0 space-y-3 overflow-auto overscroll-contain rounded-xl border bg-card p-3.5 [overflow-wrap:anywhere] sm:mx-4 sm:p-4"
          >
            <div role="status" className="flex items-center gap-2 text-sm font-medium">
              <CircleHelp className="size-4 shrink-0" aria-hidden />
              <span>
                {sessionKey === null
                  ? `${titleFor(item.session_key)} · ${t("sessionQuestion.waiting", { defaultValue: "Waiting for your input" })}`
                  : t("sessionQuestion.waiting", { defaultValue: "Waiting for your input" })}
              </span>
            </div>
            {renderCard(item)}
          </section>
        ))}
      </div>
    );
  }

  return (
    <div
      data-testid="session-questions-banner"
      className="pointer-events-none absolute inset-x-0 bottom-[calc(0.75rem+env(safe-area-inset-bottom))] z-30 px-3 sm:px-4"
    >
      <div className="pointer-events-auto mx-auto w-full max-w-[46rem] space-y-2">
        {failed && (
          <div className="rounded-xl border bg-card/95 p-3.5 text-sm shadow-lg backdrop-blur-sm sm:p-4">
            <button type="button" className="underline" onClick={refresh}>
              {t("sessionQuestion.retry", { defaultValue: "Could not load questions. Retry" })}
            </button>
          </div>
        )}
        {visible.map(item => (
          <section
            key={item.request_id}
            aria-label={t("sessionQuestion.waiting", { defaultValue: "Waiting for your input" })}
            className="max-h-[45dvh] min-w-0 space-y-3 overflow-auto overscroll-contain rounded-xl border bg-card/95 p-3.5 shadow-lg backdrop-blur-sm [overflow-wrap:anywhere] sm:p-4"
          >
            <div role="status" className="flex items-center gap-2 text-sm font-medium">
              <CircleHelp className="size-4 shrink-0" aria-hidden />
              <span>
                {titleFor(item.session_key)} · {t("sessionQuestion.waiting", { defaultValue: "Waiting for your input" })}
              </span>
            </div>
            {renderCard(item)}
          </section>
        ))}
      </div>
    </div>
  );
}
