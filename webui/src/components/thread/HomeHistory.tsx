import { ArrowLeft, ChevronRight, Eraser, History, Loader2 } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";

import { ThreadMessages } from "@/components/thread/ThreadMessages";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { useMobileBack } from "@/hooks/useMobileBack";
import { fetchHomeHistory, fetchWebuiThread, type HomeHistoryPage } from "@/lib/api";
import { projectWebuiThreadMessages } from "@/lib/thread-display-compat";
import type { WebuiThreadPersistedPayload } from "@/lib/types";
import { useClient } from "@/providers/ClientProvider";

type Entry = HomeHistoryPage["items"][number];
export type HomeDraft = { blocked: boolean; consume: () => void };
export type HomeClearRequest = { revision: number };

export function HomeHistory({
  sessionKey, revision, model, busy, empty, draft, request, refresh, onRequestHandled,
  onOpenFilePreview,
}: {
  sessionKey: string | null;
  revision: number;
  model: string;
  busy: boolean;
  empty: boolean;
  onRequestHandled: () => void;
  draft: { current: HomeDraft | null };
  request: HomeClearRequest | null;
  refresh?: () => Promise<void>;
  onOpenFilePreview?: (path: string) => void;
}) {
  const { t, i18n } = useTranslation();
  const { client, getToken } = useClient();
  const historyTriggerRef = useRef<HTMLButtonElement>(null);
  const clearTriggerRef = useRef<HTMLButtonElement>(null);
  const lastTriggerRef = useRef<HTMLButtonElement | null>(null);
  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const [mode, setMode] = useState<"clear" | "history" | null>(null);
  const [page, setPage] = useState<HomeHistoryPage | null>(null);
  const [entry, setEntry] = useState<Entry | null>(null);
  const [thread, setThread] = useState<WebuiThreadPersistedPayload | null>(null);
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [operation, setOperation] = useState("");
  const sequence = useRef(0);
  const command = useRef(false);
  const target = useRef<string | null>(null);

  const displayMessages = useMemo(
    () => (thread ? projectWebuiThreadMessages(thread.messages) : []),
    [thread],
  );

  useEffect(() => {
    const targetId = target.current;
    const container = scrollContainerRef.current;
    if (!thread || !targetId || !container) return;
    const escaped = typeof CSS !== "undefined" && typeof CSS.escape === "function"
      ? CSS.escape(targetId)
      : targetId.replace(/["\\]/g, "\\$&");
    const node = container.querySelector<HTMLElement>(
      `[data-thread-display-unit="message:${escaped}"], [data-user-prompt-id="${escaped}"]`,
    );
    node?.scrollIntoView?.({ block: "center" });
    target.current = null;
  }, [thread]);

  function close() {
    sequence.current++;
    setLoading(false);
    setMode(null);
    setThread(null);
    setEntry(null);
    setPage(null);
    setError("");
  }

  async function load(which: "clear" | "history", before?: number) {
    const id = ++sequence.current;
    setMode(which);
    setError("");
    if (which === "clear") {
      if (!sessionKey || empty || busy || !draft.current || draft.current.blocked) {
        setError(t(!sessionKey || empty ? "homeHistory.empty" : busy ? "homeHistory.busy" : "homeHistory.draft"));
        return;
      }
      setOperation(crypto.randomUUID());
    }
    setLoading(true);
    try {
      const next = await fetchHomeHistory(getToken(), before);
      if (sequence.current !== id) return;
      if (which === "clear" && (next.home_session_key !== sessionKey || next.home_revision !== revision || !next.source)) {
        setError(t("homeHistory.changed"));
        await refresh?.();
        return;
      }
      setPage(previous => before && previous ? { ...next, items: [...previous.items, ...next.items] } : next);
    } catch {
      if (sequence.current === id) setError(t("homeHistory.failed"));
    } finally {
      if (sequence.current === id) setLoading(false);
    }
  }

  async function show(item: Entry, before?: string, promptId?: string | null) {
    const id = ++sequence.current;
    setEntry(item);
    setLoading(true);
    setError("");
    try {
      const data = await fetchWebuiThread(getToken(), item.session_key, {
        limit: 40, direction: promptId ? "around" : before ? "before" : "latest", before, promptId,
      });
      if (!data || data.sessionKey !== item.session_key) throw new Error();
      if (sequence.current === id) setThread(old => before && old
        ? { ...data, messages: [...data.messages, ...old.messages] } : data);
    } catch {
      if (sequence.current === id) setError(t("homeHistory.failed"));
    } finally {
      if (sequence.current === id) setLoading(false);
    }
  }

  async function clear() {
    if (saving || !page?.source || !sessionKey || busy || draft.current?.blocked) return;
    setSaving(true);
    try {
      const originalDraft = draft.current;
      await client.requestMutation("home.clear", {
        operation_id: operation, revision, session_key: sessionKey, source: page.source, model,
      }, 20_000, operation);
      if (command.current) originalDraft?.consume();
      close();
    } catch (e) {
      setError(t(e instanceof Error && e.message.includes("home_busy") ? "homeHistory.busy" : "homeHistory.changed"));
    } finally {
      setSaving(false);
      void refresh?.().catch(() => {});
    }
  }

  useEffect(() => {
    if (request) {
      onRequestHandled();
      command.current = true;
      lastTriggerRef.current = clearTriggerRef.current;
      void load("clear");
    }
  }, [request]);

  useEffect(() => {
    async function openLink(event: Event) {
      const { key, prompt, message } = (event as CustomEvent<{
        key: string; prompt: string | null; message: string | null;
      }>).detail;
      const id = ++sequence.current;
      lastTriggerRef.current = historyTriggerRef.current;
      setMode("history");
      setLoading(true);
      setError("");
      try {
        let cursor: number | undefined;
        do {
          const history = await fetchHomeHistory(getToken(), cursor);
          if (id !== sequence.current) return;
          const item = history.items.find(row => row.session_key === key);
          if (item) {
            target.current = message;
            await show(item, undefined, prompt);
            return;
          }
          cursor = history.before ?? undefined;
        } while (cursor);
        throw new Error();
      } catch {
        if (id === sequence.current) {
          setLoading(false);
          setError(t("homeHistory.failed"));
        }
      }
    }
    window.addEventListener("kohaku-home-history", openLink);
    return () => window.removeEventListener("kohaku-home-history", openLink);
  }, [getToken, t]);

  function back() {
    if (saving) return;
    if (!entry || !page) return close();
    sequence.current++;
    setEntry(null);
    setThread(null);
    setError("");
    setLoading(false);
  }
  useMobileBack(() => { back(); return true; }, !!mode);

  const historyLabel = t("homeHistory.history");
  const clearLabel = t("homeHistory.clear");

  return (
    <>
      <Button
        ref={historyTriggerRef}
        type="button"
        size="icon"
        variant="ghost"
        data-testid="home-history-button"
        className="touch-target h-7 w-7 shrink-0 rounded-md text-muted-foreground hover:bg-accent/35 hover:text-foreground"
        aria-label={historyLabel}
        title={historyLabel}
        onClick={() => {
          lastTriggerRef.current = historyTriggerRef.current;
          void load("history");
        }}
      >
        <History className="h-3.5 w-3.5" aria-hidden />
      </Button>
      <Button
        ref={clearTriggerRef}
        type="button"
        size="icon"
        variant="ghost"
        data-testid="home-clear-button"
        disabled={!sessionKey || empty}
        className="touch-target h-7 w-7 shrink-0 rounded-md text-muted-foreground hover:bg-accent/35 hover:text-foreground disabled:opacity-40"
        aria-label={clearLabel}
        title={clearLabel}
        onClick={() => {
          lastTriggerRef.current = clearTriggerRef.current;
          command.current = false;
          void load("clear");
        }}
      >
        <Eraser className="h-3.5 w-3.5" aria-hidden />
      </Button>

      <Dialog open={!!mode} onOpenChange={open => { if (!open && !saving) close(); }}>
        <DialogContent
          onCloseAutoFocus={e => {
            e.preventDefault();
            lastTriggerRef.current?.focus();
          }}
          className={
            mode === "history"
              ? "flex max-h-[88dvh] w-[min(94vw,52rem)] max-w-[52rem] flex-col gap-0 overflow-hidden p-0 max-sm:fixed max-sm:inset-0 max-sm:h-dvh max-sm:max-h-dvh max-sm:w-screen max-sm:max-w-none max-sm:rounded-none max-sm:pb-[env(safe-area-inset-bottom)] max-sm:pt-[env(safe-area-inset-top)]"
              : "max-w-md"
          }
        >
          {mode === "clear" ? (
            <>
              <DialogTitle className="pr-8">{t("homeHistory.confirm")}</DialogTitle>
              <DialogDescription>{t("homeHistory.description")}</DialogDescription>
              {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
              {loading && (
                <p role="status" className="flex items-center gap-2 text-sm text-muted-foreground">
                  <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden />
                  {t("common.loading")}
                </p>
              )}
              <div className="flex justify-end gap-2">
                <Button variant="outline" disabled={saving} onClick={close}>
                  {t("common.cancel")}
                </Button>
                {!error && (
                  <Button disabled={busy || saving || !page?.source} onClick={clear}>
                    {clearLabel}
                  </Button>
                )}
              </div>
            </>
          ) : (
            <>
              <div className="flex shrink-0 items-center gap-2 border-b border-border/60 px-4 py-3 pr-12">
                {entry && page ? (
                  <Button
                    variant="ghost"
                    size="icon"
                    className="touch-target h-7 w-7 shrink-0 rounded-md text-muted-foreground hover:bg-accent/50 hover:text-foreground"
                    onClick={back}
                    aria-label={historyLabel}
                  >
                    <ArrowLeft className="h-4 w-4" aria-hidden />
                  </Button>
                ) : null}
                <div className="min-w-0 flex-1">
                  <DialogTitle className="truncate text-[15px] font-medium">
                    {entry?.title || historyLabel}
                  </DialogTitle>
                  {entry ? (
                    <time
                      className="block text-[11.5px] text-muted-foreground"
                      dateTime={entry.cleared_at}
                    >
                      {new Date(entry.cleared_at).toLocaleString(i18n.language, {
                        dateStyle: "medium",
                        timeStyle: "short",
                      })}
                    </time>
                  ) : null}
                </div>
                <DialogDescription className="sr-only">
                  {t("homeHistory.readOnly")}
                </DialogDescription>
              </div>

              <div
                ref={scrollContainerRef}
                className="min-h-0 flex-1 overflow-y-auto overscroll-contain px-4 py-4 sm:px-6"
              >
                {error ? (
                  <p role="alert" className="py-4 text-center text-sm text-destructive">
                    {error}
                  </p>
                ) : null}

                {entry ? (
                  <div className="mx-auto w-full max-w-[46rem]">
                    {thread?.page?.before_cursor && thread.page.has_more_before ? (
                      <div className="mb-3 flex justify-center">
                        <Button
                          variant="ghost"
                          size="sm"
                          className="rounded-full text-xs text-muted-foreground"
                          disabled={loading}
                          onClick={() => void show(entry, thread.page?.before_cursor ?? undefined)}
                        >
                          {t("homeHistory.older")}
                        </Button>
                      </div>
                    ) : null}
                    {loading && displayMessages.length === 0 ? (
                      <p role="status" className="flex items-center justify-center gap-2 py-12 text-sm text-muted-foreground">
                        <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
                        {t("common.loading")}
                      </p>
                    ) : displayMessages.length > 0 ? (
                      <ThreadMessages
                        messages={displayMessages}
                        isStreaming={false}
                        onOpenFilePreview={onOpenFilePreview}
                      />
                    ) : !error ? (
                      <p className="py-12 text-center text-sm text-muted-foreground">
                        {t("homeHistory.none")}
                      </p>
                    ) : null}
                  </div>
                ) : (
                  <div className="space-y-1">
                    {loading && !page ? (
                      <p role="status" className="flex items-center justify-center gap-2 py-12 text-sm text-muted-foreground">
                        <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
                        {t("common.loading")}
                      </p>
                    ) : null}
                    {page?.items.length === 0 ? (
                      <p className="py-12 text-center text-sm text-muted-foreground">
                        {t("homeHistory.none")}
                      </p>
                    ) : null}
                    {page?.items.map(item => (
                      <button
                        type="button"
                        key={item.session_key}
                        onClick={() => void show(item)}
                        className="flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left transition-colors hover:bg-muted/70"
                      >
                        <span className="min-w-0 flex-1">
                          <span className="block truncate text-[13.5px] font-medium text-foreground">
                            {item.title}
                          </span>
                          <time
                            className="mt-0.5 block text-[11.5px] text-muted-foreground"
                            dateTime={item.cleared_at}
                          >
                            {new Date(item.cleared_at).toLocaleString(i18n.language, {
                              dateStyle: "medium",
                              timeStyle: "short",
                            })}
                          </time>
                        </span>
                        <ChevronRight className="size-4 shrink-0 text-muted-foreground/70" aria-hidden />
                      </button>
                    ))}
                    {page?.before ? (
                      <div className="pt-2 flex justify-center">
                        <Button
                          variant="ghost"
                          size="sm"
                          disabled={loading}
                          className="rounded-full text-xs text-muted-foreground"
                          onClick={() => void load("history", page.before ?? undefined)}
                        >
                          {t("homeHistory.older")}
                        </Button>
                      </div>
                    ) : null}
                  </div>
                )}
              </div>
            </>
          )}
        </DialogContent>
      </Dialog>
    </>
  );
}
