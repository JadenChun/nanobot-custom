import { useCallback, useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { fetchSessionQuestions, type SessionQuestion, type WebUIMutationTransport } from "@/lib/api";
import { SessionQuestionCard } from "./SessionQuestionCard";

export function SessionQuestions({ transport, getToken, sessionKey, titleFor, connected }: {
  transport: WebUIMutationTransport;
  getToken: () => string;
  sessionKey: string | null;
  titleFor: (key: string) => string;
  connected: boolean;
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
  return (
    <section className="max-h-[45dvh] shrink-0 overflow-auto overscroll-contain border-b bg-background px-4 py-3">
      {failed && <button type="button" className="text-sm underline" onClick={refresh}>
        {t("sessionQuestion.retry", { defaultValue: "Could not load questions. Retry" })}
      </button>}
      {visible.map(item => (
        <div key={item.request_id} className="mx-auto max-w-2xl space-y-2 py-1 [overflow-wrap:anywhere]">
          <p role="status" className="text-xs text-muted-foreground">
            {titleFor(item.session_key)} · {t("sessionQuestion.waiting", { defaultValue: "Waiting for your input" })}
          </p>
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
        </div>
      ))}
    </section>
  );
}
