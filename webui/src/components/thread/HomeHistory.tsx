import { ArrowLeft, ChevronRight, History, MessageSquarePlus, MoreHorizontal } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";

import { AttachmentTile } from "@/components/AttachmentTile";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu";
import { useMobileBack } from "@/hooks/useMobileBack";
import { fetchHomeHistory, fetchWebuiThread, type HomeHistoryPage } from "@/lib/api";
import type { WebuiThreadPersistedPayload } from "@/lib/types";
import { useClient } from "@/providers/ClientProvider";

type Entry = HomeHistoryPage["items"][number];
export type HomeDraft = { blocked: boolean; consume: () => void };
export type HomeClearRequest = { revision: number };

export function HomeHistory({
  sessionKey, revision, model, busy, empty, draft, request, refresh, onRequestHandled,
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
}) {
  const { t, i18n } = useTranslation();
  const { client, getToken } = useClient();
  const trigger = useRef<HTMLButtonElement>(null);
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
  const match = useRef<HTMLElement>(null);
  useEffect(() => {
    if (thread && target.current) {
      match.current?.scrollIntoView?.({ block: "center" });
      target.current = null;
    }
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
      void load("clear");
    }
  }, [request]);

  useEffect(() => {
    async function openLink(event: Event) {
      const { key, prompt, message } = (event as CustomEvent<{
        key: string; prompt: string | null; message: string | null;
      }>).detail;
      const id = ++sequence.current;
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

  return <>
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button ref={trigger} size="icon" variant="ghost" className="touch-target size-8"
          aria-label={t("homeHistory.menu")}><MoreHorizontal className="size-4" /></Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end">
        <DropdownMenuItem className="touch-target gap-2" onSelect={() => void load("history")}>
          <History className="size-4" />{t("homeHistory.history")}
        </DropdownMenuItem>
        <DropdownMenuItem disabled={!sessionKey || empty} className="touch-target gap-2" onSelect={() => {
          command.current = false;
          void load("clear");
        }}>
          <MessageSquarePlus className="size-4" />{t("homeHistory.clear")}
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
    <Dialog open={!!mode} onOpenChange={open => { if (!open && !saving) close(); }}>
      <DialogContent onCloseAutoFocus={e => { e.preventDefault(); trigger.current?.focus(); }}
        className={mode === "history" ? "flex max-h-[85dvh] max-w-2xl flex-col gap-3 overflow-hidden p-4 max-sm:fixed max-sm:inset-0 max-sm:h-dvh max-sm:max-h-dvh max-sm:rounded-none max-sm:pb-[max(1rem,env(safe-area-inset-bottom))] max-sm:pt-[max(1rem,env(safe-area-inset-top))]" : ""}>
        <DialogTitle className="flex min-w-0 items-center gap-2 pr-8">
          {entry && page && <Button variant="ghost" size="icon" className="touch-target" onClick={back}
            aria-label={t("homeHistory.history")}><ArrowLeft className="size-4" /></Button>}
          <span className="truncate">{entry?.title || t(mode === "clear" ? "homeHistory.confirm" : "homeHistory.history")}</span>
        </DialogTitle>
        <DialogDescription className={mode === "history" ? "sr-only" : ""}>
          {t(mode === "clear" ? "homeHistory.description" : "homeHistory.readOnly")}
        </DialogDescription>
        {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
        {loading && <p role="status" className="text-sm text-muted-foreground">{t("common.loading")}</p>}
        {mode === "clear" ? (
          <div className="flex justify-end gap-2">
            <Button variant="outline" disabled={saving} onClick={close}>{t("common.cancel")}</Button>
            {!error && <Button disabled={busy || saving || !page?.source} onClick={clear}>{t("homeHistory.clear")}</Button>}
          </div>
        ) : (
          <div className="min-h-0 overflow-y-auto overscroll-contain">
            {entry ? <>
              {thread?.page?.before_cursor && thread.page.has_more_before &&
                <Button variant="ghost" className="w-full" disabled={loading}
                  onClick={() => void show(entry, thread.page?.before_cursor ?? undefined)}>{t("homeHistory.older")}</Button>}
              {thread?.messages.filter(m => (m.role === "assistant" || m.role === "user") && (!m.kind || m.kind === "message"))
                .map(m => <article key={m.id} ref={target.current === m.id ? match : undefined} className="space-y-1 border-b py-3 text-sm last:border-none">
                  <h3 className="font-medium text-muted-foreground">{m.role === "user" ? t("homeHistory.you") : "Kohaku"}</h3>
                  <p className="whitespace-pre-wrap [overflow-wrap:anywhere]">{m.content}</p>
                  {!m.media?.length && m.images?.map((a, i) => <AttachmentTile key={i}
                    attachment={{ ...a, kind: a.kind === "file" || a.kind === "video" ? a.kind : "image" }} />)}
                  {m.media?.map((a, i) => <AttachmentTile key={i} attachment={a} />)}
                </article>)}
            </> : <>
              {page?.items.length === 0 && <p className="py-6 text-center text-sm text-muted-foreground">{t("homeHistory.none")}</p>}
              {page?.items.map(item => <button type="button" key={item.session_key} onClick={() => void show(item)}
                className="flex w-full items-center gap-3 rounded-lg p-3 text-left hover:bg-muted">
                <span className="min-w-0 flex-1">
                  <time className="block text-xs text-muted-foreground" dateTime={item.cleared_at}>
                    {new Date(item.cleared_at).toLocaleString(i18n.language, {dateStyle:"medium",timeStyle:"short"})}
                  </time>
                  <span className="block truncate text-sm font-medium">{item.title}</span>
                </span><ChevronRight className="size-4 shrink-0 text-muted-foreground" />
              </button>)}
              {page?.before && <Button variant="ghost" disabled={loading} className="w-full"
                onClick={() => void load("history", page.before ?? undefined)}>{t("homeHistory.older")}</Button>}
            </>}
          </div>
        )}
      </DialogContent>
    </Dialog>
  </>;
}
