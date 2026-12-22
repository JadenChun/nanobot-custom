import { Bell, ChevronDown, Circle, Pin, StickyNote, Trash2 } from "lucide-react";
import { MarkdownText } from "@/components/MarkdownText";
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { readBoard } from "@/lib/api";
import { useClient } from "@/providers/ClientProvider";

interface Item {
  id: string;
  revision: number;
}
interface Note extends Item {
  title: string;
  body: string;
  pinned: boolean;
}
interface Reminder extends Item {
  text: string;
  due: number;
  state: string;
  schedule: { kind: string; tz: string; expr?: string; everyMs?: number };
  source?: { key: string };
  note_id?: string;
}

type NoteBlock =
  | { kind: "markdown"; text: string; startLine: number }
  | { kind: "task"; lineIndex: number; checked: boolean; text: string };

export function parseNoteBlocks(body: string): NoteBlock[] {
  const lines = body.split("\n");
  const blocks: NoteBlock[] = [];
  let mdLines: string[] = [];
  let mdStart = 0;
  let fence: string | null = null;

  const flushMd = () => {
    if (mdLines.length > 0) {
      blocks.push({ kind: "markdown", text: mdLines.join("\n"), startLine: mdStart });
      mdLines = [];
    }
  };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const fenceMatch = /^\s*(`{3,}|~{3,})/.exec(line);
    if (fenceMatch) {
      const marker = fenceMatch[1][0];
      if (!fence) {
        fence = marker;
      } else if (fence === marker) {
        fence = null;
      }
      if (mdLines.length === 0) mdStart = i;
      mdLines.push(line);
      continue;
    }
    const task = !fence ? /^\s*[-*] \[([ xX])\] (.*)/.exec(line) : null;
    if (task) {
      flushMd();
      blocks.push({
        kind: "task",
        lineIndex: i,
        checked: task[1] !== " ",
        text: task[2],
      });
    } else {
      if (mdLines.length === 0) mdStart = i;
      mdLines.push(line);
    }
  }
  flushMd();
  return blocks;
}

const link =
  "touch-target rounded-md px-2 py-1 text-xs text-muted-foreground hover:bg-accent hover:text-foreground";
const field =
  "min-w-0 w-full resize-none rounded bg-transparent px-1 outline-none focus:ring-1 focus:ring-ring";
const changed = (kind?: "note" | "reminder") =>
  window.dispatchEvent(new CustomEvent("board-change", { detail: { kind } }));

function matchesBoardChange(listKind: string, event: Event): boolean {
  const detail = (event as CustomEvent<{ kind?: string }>).detail;
  const changedKind = detail?.kind;
  if (!changedKind) return true;
  if (listKind === "notes") return changedKind === "note";
  return changedKind === "reminder";
}

function useList<T extends Item>(kind: string, active: boolean, session = "") {
  const { t } = useTranslation();
  const { getToken } = useClient();
  const [rows, setRows] = useState<T[]>([]);
  const [limit, setLimit] = useState(kind === "notes" ? 2 : 3);
  const [more, setMore] = useState(false);
  const [error, setError] = useState(false);
  const [ready, setReady] = useState(false);
  useEffect(() => {
    setRows([]);
    setReady(false);
    setLimit(kind === "notes" ? 2 : 3);
  }, [kind, session]);
  useEffect(() => {
    if (!active) return;
    let serial = 0;
    let scrolled = "";
    async function load() {
      const n = ++serial;
      try {
        const result: T[] = [];
        let hasMore = true;
        const target = new URLSearchParams(location.hash.split("?")[1]).get(
          kind,
        );
        while (
          hasMore &&
          (result.length < limit ||
            (target && !result.some((x) => x.id === target)))
        ) {
          const page = await readBoard<T>(
            getToken(),
            kind,
            result.length,
            session,
          );
          if (n !== serial) return;
          result.push(...page.items);
          hasMore = page.more && page.items.length > 0;
        }
        const count = Math.max(
          limit,
          result.findIndex((x) => x.id === target) + 1,
        );
        setRows(result.slice(0, count));
        setMore(hasMore || result.length > count);
        if (target && target !== scrolled)
          requestAnimationFrame(() => {
            const item = document.getElementById(target);
            if (item && n === serial) {
              item.scrollIntoView?.({ block: "nearest" });
              scrolled = target;
            }
          });
        if (!target) scrolled = "";
        setReady(true);
        setError(false);
      } catch (reason) {
        if (n !== serial) return;
        if (
          reason instanceof Error &&
          /owner_required|Unauthorized/.test(reason.message)
        )
          setRows([]);
        setError(true);
      }
    }
    void load();
    const timer = setInterval(() => {
      if (!document.hidden) void load();
    }, 15000);
    const onBoardChange = (event: Event) => {
      if (matchesBoardChange(kind, event)) void load();
    };
    const events = [
      "focus",
      "nanobot-native-resume",
      "hashchange",
      "nanobot:desktop-show",
    ];
    window.addEventListener("board-change", onBoardChange);
    events.forEach((e) => window.addEventListener(e, load));
    return () => {
      serial++;
      clearInterval(timer);
      window.removeEventListener("board-change", onBoardChange);
      events.forEach((e) => window.removeEventListener(e, load));
    };
  }, [active, getToken, kind, limit, session]);
  return {
    rows,
    more,
    ready,
    footer: (
      <>
        {error && (
          <button className={link} onClick={() => changed(kind === "notes" ? "note" : "reminder")}>
            {t("board.refreshError", { defaultValue: "Could not refresh. Retry" })}
          </button>
        )}
        {more && (
          <button className={link} onClick={() => setLimit((n) => n + 10)}>
            {t("board.showMore", { defaultValue: "Show more" })}
          </button>
        )}
      </>
    ),
  };
}

function NoteEditor({
  note,
  onCreated,
  onDeleted,
}: {
  note: Note;
  onCreated?: (n: Note) => void;
  onDeleted?: (id: string) => void;
}) {
  const { t } = useTranslation();
  const { client } = useClient();
  const [draft, setDraft] = useState(note);
  const [editing, setEditing] = useState(!note.id);
  const [issue, setIssue] = useState("");
  const latest = useRef(note);
  const saved = useRef(note);
  const pending = useRef<{ value: Note; op: string } | null>(null);
  const busy = useRef(false);
  const mounted = useRef(true);
  const timer = useRef<ReturnType<typeof setTimeout>>();
  const [dirty, setDirty] = useState(false);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      clearTimeout(timer.current);
    };
  }, []);

  useEffect(() => {
    if (!dirty && note.revision > saved.current.revision) {
      saved.current = latest.current = note;
      setDraft(note);
    }
  }, [note, dirty]);

  useEffect(() => {
    if (!dirty) return;
    const warn = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = true;
    };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);

  async function save() {
    clearTimeout(timer.current);
    if (busy.current || latest.current === saved.current) return;
    if (!latest.current.title.trim() && !latest.current.body.trim()) {
      if (saved.current.id)
        setIssue(t("board.noteEmptyError", { defaultValue: "A note needs a title or text." }));
      return;
    }
    busy.current = true;
    const prev = saved.current;
    const { value, op } = (pending.current ??= {
      value: latest.current,
      op: crypto.randomUUID(),
    });
    const { title, body, pinned } = value;
    try {
      const updated = await client.requestMutation<Note>(
        "board.change",
        {
          action: prev.id ? "note.update" : "note.create",
          operation_id: op,
          id: prev.id,
          revision: prev.revision,
          title,
          body,
          pinned,
        },
        20000,
        op,
      );
      pending.current = null;
      saved.current = updated;
      if (!mounted.current) return;
      setIssue("");
      if (latest.current === value) {
        latest.current = updated;
        setDraft(updated);
        setDirty(false);
        onCreated?.(updated);
        changed("note");
      } else {
        timer.current = setTimeout(save, 0);
      }
    } catch (e) {
      if (!mounted.current) return;
      const msg = e instanceof Error ? e.message : t("board.saveError", { defaultValue: "Could not save." });
      setIssue(msg);
      if (/conflict|Invalid|missing/i.test(String(e))) pending.current = null;
      if (/conflict/i.test(String(e))) changed("note");
    } finally {
      busy.current = false;
    }
  }

  async function remove() {
    const current = saved.current;
    if (!current.id || busy.current) return;
    if (!window.confirm(t("board.deleteNoteConfirm", { defaultValue: "Delete this note?" }))) {
      return;
    }
    clearTimeout(timer.current);
    busy.current = true;
    const op = crypto.randomUUID();
    try {
      await client.requestMutation(
        "board.change",
        {
          action: "note.delete",
          operation_id: op,
          id: current.id,
          revision: current.revision,
        },
        20000,
        op,
      );
      pending.current = null;
      if (mounted.current) {
        setDirty(false);
        setIssue("");
      }
      onDeleted?.(current.id);
      changed("note");
    } catch (e) {
      if (!mounted.current) return;
      setIssue(e instanceof Error ? e.message : t("board.deleteError", { defaultValue: "Could not delete." }));
      if (/conflict/i.test(String(e))) changed("note");
    } finally {
      busy.current = false;
    }
  }

  function edit(change: Partial<Note>) {
    latest.current = { ...latest.current, ...change };
    setDraft(latest.current);
    setDirty(true);
    clearTimeout(timer.current);
    timer.current = setTimeout(save, 600);
  }

  const lines = draft.body.split("\n");
  const blocks = parseNoteBlocks(draft.body);

  return (
    <article
      id={note.id}
      className="min-w-0 scroll-mt-24 border-t border-border/60 py-3 last:pb-0 [overflow-wrap:anywhere]"
      onBlur={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget)) {
          setEditing(false);
          void save();
        }
      }}
    >
      <div className="flex items-center gap-1">
        <input
          aria-label={t("board.noteTitleLabel", { defaultValue: "Note title" })}
          className={field + " text-sm font-semibold"}
          maxLength={200}
          placeholder={t("board.noteTitlePlaceholder", { defaultValue: "Title" })}
          value={draft.title}
          onChange={(e) => edit({ title: e.target.value })}
        />
        <button
          className={link + " shrink-0 aria-pressed:bg-accent aria-pressed:text-foreground"}
          aria-label={draft.pinned ? t("board.unpin") : t("board.pin")}
          title={draft.pinned ? t("board.unpin") : t("board.pin")}
          aria-pressed={draft.pinned}
          onClick={() => edit({ pinned: !draft.pinned })}
        >
          <Pin className="size-4" fill={draft.pinned ? "currentColor" : "none"} aria-hidden />
        </button>
        {saved.current.id && (
          <button
            className={link}
            title={t("board.deleteNote")}
            aria-label={t("board.deleteNote", { defaultValue: "Delete note" })}
            onClick={() => void remove()}
          >
            <Trash2 className="size-4" aria-hidden />
          </button>
        )}
      </div>
      {editing ? (
        <textarea
          autoFocus
          aria-label={t("board.noteTextLabel", { defaultValue: "Note text" })}
          className={field + " text-sm leading-6"}
          rows={Math.min(16, Math.max(3, lines.length))}
          placeholder={t("board.noteTextPlaceholder", { defaultValue: "Write a note…" })}
          maxLength={16000}
          value={draft.body}
          onChange={(e) => edit({ body: e.target.value })}
        />
      ) : (
        <div
          role="button"
          tabIndex={0}
          aria-label={t("board.editNoteText", { defaultValue: "Edit note text" })}
          className="mt-1 min-h-10 cursor-text break-words px-1 text-sm leading-relaxed text-foreground/85"
          onClick={() => setEditing(true)}
          onKeyDown={(e) => {
            if (e.key === "Enter") setEditing(true);
          }}
        >
          {blocks.map((block) =>
            block.kind === "task" ? (
              <label
                key={block.lineIndex}
                onClick={(event) => event.stopPropagation()}
                className="flex items-start gap-2 break-words text-sm"
              >
                <input
                  type="checkbox"
                  className="mt-1"
                  checked={block.checked}
                  onChange={(e) => {
                    const nextLines = draft.body.split("\n");
                    nextLines[block.lineIndex] = nextLines[block.lineIndex].replace(
                      /\[[ xX]\]/,
                      e.target.checked ? "[x]" : "[ ]",
                    );
                    edit({ body: nextLines.join("\n") });
                  }}
                />
                <span className="min-w-0 flex-1">
                  <MarkdownText>{block.text || " "}</MarkdownText>
                </span>
              </label>
            ) : (
              <MarkdownText key={block.startLine}>{block.text || " "}</MarkdownText>
            ),
          )}
        </div>
      )}
      {issue ? (
        <div role="alert" className="text-xs">
          {issue}
          {note.revision > saved.current.revision ? (
            <>
              <pre className="whitespace-pre-wrap">
                {t("board.savedVersion", { defaultValue: "Saved version" })} — {note.title}
                {"\n"}
                {note.body}
              </pre>
              <button
                className={link}
                onClick={() => {
                  saved.current = latest.current = note;
                  pending.current = null;
                  setDraft(note);
                  setDirty(false);
                  setIssue("");
                }}
              >
                {t("board.useSavedVersion", { defaultValue: "Use saved version" })}
              </button>
              <button
                className={link}
                onClick={() => {
                  saved.current = note;
                  pending.current = null;
                  void save();
                }}
              >
                {t("board.saveMyVersion", { defaultValue: "Save my version" })}
              </button>
            </>
          ) : (
            <button className={link} onClick={() => void save()}>
              {t("board.retry", { defaultValue: "Retry" })}
            </button>
          )}
        </div>
      ) : (
        dirty && (
          <span className="text-xs text-muted-foreground">
            {t("board.unsavedChanges", { defaultValue: "Unsaved changes" })}
          </span>
        )
      )}
    </article>
  );
}

function Notes({ active }: { active: boolean }) {
  const { t } = useTranslation();
  const { rows, footer, more, ready } = useList<Note>("notes", active);
  const [newNote, setNewNote] = useState<Note | null>(null);
  const [held, setHeld] = useState<Note[]>([]);

  useEffect(() => {
    if (!held.length) return;
    const rowIds = new Set(rows.map((r) => r.id));
    if (held.some((h) => rowIds.has(h.id))) {
      setHeld((old) => old.filter((h) => !rowIds.has(h.id)));
    }
  }, [rows, held]);

  const visible = rows.slice();
  for (const n of held)
    if (!visible.some((row) => row.id === n.id)) visible.push(n);
  const draftKey = useRef(crypto.randomUUID());
  const keys = useRef(new Map<string, string>());
  return (
    <section
      className="min-w-0 rounded-xl border border-border/70 bg-muted/20 p-4"
      aria-labelledby="board-notes"
    >
      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
        <h2 id="board-notes" tabIndex={-1} className="flex min-w-0 scroll-mt-24 flex-wrap items-center gap-2 text-base font-semibold [overflow-wrap:anywhere]">
          <StickyNote className="size-4 text-muted-foreground" aria-hidden />
          {t("board.notes")}
          {ready && <span className="rounded-full bg-muted px-2 py-0.5 text-xs font-medium text-muted-foreground">{visible.length}{more && "+"}</span>}
        </h2>
        <button
          className={link}
          onClick={() => {
            if (!newNote || window.confirm(t("board.discardDraft", { defaultValue: "Discard this draft?" })))
              setNewNote(
                newNote
                  ? null
                  : { id: "", revision: 0, body: "", title: "", pinned: false },
              );
          }}
        >
          {newNote
            ? t("board.closeDraft", { defaultValue: "Close draft" })
            : t("board.newNote", { defaultValue: "+ New note" })}
        </button>
      </div>
      {ready && !newNote && visible.length === 0 ? (
        <p className="text-[13px] text-muted-foreground">
          {t("board.noNotes", { defaultValue: "No notes" })}
        </p>
      ) : (
        <div className="grid min-w-0 grid-cols-1">
          {(newNote ? [newNote, ...visible] : visible).map((n) => (
            <NoteEditor
              key={n.id ? (keys.current.get(n.id) ?? n.id) : draftKey.current}
              note={n}
              onCreated={
                n.id
                  ? undefined
                  : (created) => {
                      keys.current.set(created.id, draftKey.current);
                      draftKey.current = crypto.randomUUID();
                      setHeld((old) => [created, ...old]);
                      setNewNote(null);
                    }
              }
              onDeleted={(id) => setHeld((old) => old.filter((item) => item.id !== id))}
            />
          ))}
        </div>
      )}
      {footer}
    </section>
  );
}

function ReminderRow({ r }: { r: Reminder }) {
  const { t, i18n } = useTranslation();
  const { client } = useClient();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [edit, setEdit] = useState<string | null>(null);
  const pendingOp = useRef<{ sig: string; op: string } | null>(null);
  const interval = r.schedule.kind === "every";
  const recurring = r.schedule.kind !== "at";
  async function change(action: string, params: Record<string, unknown> = {}) {
    const sig = JSON.stringify([action, r.id, r.revision, params]);
    const op =
      pendingOp.current?.sig === sig
        ? pendingOp.current.op
        : crypto.randomUUID();
    pendingOp.current = { sig, op };
    setBusy(true);
    try {
      await client.requestMutation(
        "board.change",
        {
          action: "reminder." + action,
          id: r.id,
          revision: r.revision,
          operation_id: op,
          ...params,
        },
        20000,
        op,
      );
      pendingOp.current = null;
      setEdit(null);
      setError("");
    } catch (e) {
      setError(String(e));
      if (/conflict|Invalid|missing|closed|future/i.test(String(e))) {
        pendingOp.current = null;
      }
    } finally {
      setBusy(false);
      changed("reminder");
    }
  }
  const overdue = r.due <= Date.now() && r.state === "active";
  return (
    <div
      id={r.id}
      className="flex scroll-mt-24 items-start gap-1 border-t border-border/60 py-2 text-sm last:pb-0"
    >
      {r.state === "active" && (
        <button
          aria-label={t("board.completeReminder", { defaultValue: "Complete {{text}}", text: r.text })}
          disabled={busy}
          className="touch-target inline-flex size-8 shrink-0 items-center justify-center text-muted-foreground hover:text-foreground"
          onClick={() => change("complete")}
        >
          <Circle className="size-4" aria-hidden />
        </button>
      )}
      <details className="group min-w-0 flex-1">
        <summary className="grid min-h-11 cursor-pointer grid-cols-[minmax(0,1fr)_auto] items-center gap-x-2 gap-y-1 py-1.5">
          <span className="font-medium [overflow-wrap:anywhere]">{r.text}</span>
          <ChevronDown className="size-4 text-muted-foreground group-open:rotate-180" aria-hidden />
          <span
            className={
              overdue
                ? "text-xs text-destructive"
                : "text-xs text-muted-foreground"
            }
          >
            {overdue ? t("board.overduePrefix", { defaultValue: "Overdue · " }) : ""}
            {new Date(r.due).toLocaleString(i18n.language, { dateStyle: "medium", timeStyle: "short" })}
            {recurring ? " ↻" : ""}
          </span>
        </summary>
        {r.source && (
          <a
            className={link}
            href={"#/chat/" + encodeURIComponent(r.source.key)}
          >
            {t("board.openChat", { defaultValue: "Open chat" })}
          </a>
        )}
        {r.note_id && (
          <a className={link} href={"#/projects?notes=" + r.note_id}>
            {t("board.openNote", { defaultValue: "Open note" })}
          </a>
        )}
        {r.state === "active" ? (
          <fieldset
            disabled={busy}
            className="flex flex-wrap items-center gap-1"
          >
            <button
              className={link}
              onClick={() => change("snooze", { in_seconds: 600 })}
            >
              {t("board.snooze10m", { defaultValue: "Snooze 10 min" })}
            </button>
            <button
              className={link}
              onClick={() =>
                setEdit(
                  interval
                    ? String((r.schedule.everyMs ?? 0) / 1000)
                    : recurring
                      ? (r.schedule.expr ?? "")
                      : new Date(
                          r.due - new Date(r.due).getTimezoneOffset() * 60000,
                        )
                          .toISOString()
                          .slice(0, 16),
                )
              }
            >
              {t("board.reschedule", { defaultValue: "Reschedule" })}
            </button>
            {edit !== null && (
              <form
                className="flex w-full flex-wrap items-center gap-1"
                onSubmit={(event) => {
                  event.preventDefault();
                  if (
                    recurring &&
                    !window.confirm(
                      t("board.rescheduleSeriesConfirm", {
                        defaultValue: "Reschedule the whole series?",
                      }),
                    )
                  ) {
                    return;
                  }
                  void change(
                    "reschedule",
                    interval
                      ? { every_seconds: Math.trunc(Number(edit)), tz: r.schedule.tz }
                      : recurring
                        ? { cron_expr: edit, tz: r.schedule.tz }
                        : { at: new Date(edit).toISOString() },
                  );
                }}
              >
                <label className="min-w-0 flex-1 text-xs">
                  {interval
                    ? t("board.intervalSeconds", { defaultValue: "Interval in seconds" })
                    : recurring
                      ? t("board.cronScheduleIn", { defaultValue: "Cron schedule in {{tz}}", tz: r.schedule.tz })
                      : t("board.localDateTime", { defaultValue: "Local date and time" })}
                  <input
                    required
                    className={field}
                    type={
                      interval
                        ? "number"
                        : recurring
                          ? "text"
                          : "datetime-local"
                    }
                    min={interval ? 60 : undefined}
                    step={interval ? 1 : undefined}
                    value={edit}
                    onChange={(event) => setEdit(event.target.value)}
                  />
                </label>
                <button className={link}>{t("board.save", { defaultValue: "Save" })}</button>
                <button
                  className={link}
                  type="button"
                  onClick={() => setEdit(null)}
                >
                  {t("board.discard", { defaultValue: "Discard" })}
                </button>
              </form>
            )}
            <button
              className={link}
              onClick={() => {
                if (
                  window.confirm(
                    recurring
                      ? t("board.cancelSeriesConfirm", { defaultValue: "Cancel the whole series?" })
                      : t("board.cancelReminderConfirm", { defaultValue: "Cancel this reminder?" }),
                  )
                )
                  void change("cancel");
              }}
            >
              {recurring
                ? t("board.cancelSeries", { defaultValue: "Cancel series" })
                : t("board.cancel", { defaultValue: "Cancel" })}
            </button>
          </fieldset>
        ) : (
          r.state
        )}
      </details>
      {error && <span role="alert">{error}</span>}
    </div>
  );
}

function hashTargetsHistory(): boolean {
  return Boolean(new URLSearchParams(location.hash.split("?")[1]).get("history"));
}

export function BoardSections({ active }: { active: boolean }) {
  const { t } = useTranslation();
  const [history, setHistory] = useState(hashTargetsHistory);
  useEffect(() => {
    const syncHistory = () => {
      if (hashTargetsHistory()) setHistory(true);
    };
    syncHistory();
    window.addEventListener("hashchange", syncHistory);
    return () => window.removeEventListener("hashchange", syncHistory);
  }, []);
  const list = useList<Reminder>(history ? "history" : "reminders", active);
  return (
    <div className="board-tools grid min-w-0 grid-cols-1 items-start gap-5">
      <section
        className="min-w-0 rounded-xl border border-border/70 bg-muted/20 p-4"
        aria-labelledby="board-reminders"
      >
        <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
          <h2 id="board-reminders" tabIndex={-1} className="flex min-w-0 scroll-mt-24 flex-wrap items-center gap-2 text-base font-semibold [overflow-wrap:anywhere]">
            <Bell className="size-4 text-muted-foreground" aria-hidden />
            {t("board.reminders")}
            {list.ready && <span className="rounded-full bg-muted px-2 py-0.5 text-xs font-medium text-muted-foreground">{list.rows.length}{list.more && "+"}</span>}
          </h2>
          <button className={link} onClick={() => setHistory(!history)}>
            {history
              ? t("board.upcoming", { defaultValue: "Upcoming" })
              : t("board.history", { defaultValue: "History" })}
          </button>
        </div>
        {list.rows.map((r) => (
          <ReminderRow r={r} key={r.id} />
        ))}
        {list.ready && !list.rows.length && (
          <p className="text-[13px] text-muted-foreground">
            {t("board.noReminders", { defaultValue: "No reminders" })}
          </p>
        )}
        {list.footer}
      </section>
      <Notes active={active} />
    </div>
  );
}

export function BoardNotices({ session }: { session: string }) {
  const { t } = useTranslation();
  const list = useList<Reminder>("notices", true, session);
  if (!list.rows.length) return null;
  return (
    <details
      className="mx-auto max-h-40 w-full max-w-[760px] overflow-auto px-4 text-sm"
      open
    >
      <summary className="cursor-pointer text-xs text-muted-foreground">
        {t("board.reminders", { defaultValue: "Reminders" })}
      </summary>
      {list.rows.map((r) => (
        <a
          className="block truncate"
          key={r.id}
          href={
            "#/projects?" +
            (r.state === "active" ? "reminders=" : "history=") +
            encodeURIComponent(r.id)
          }
        >
          {r.text} · {r.state}
        </a>
      ))}
      {list.footer}
    </details>
  );
}

interface Alarm extends Reminder {
  generation: number;
}
declare global {
  interface Window {
    syncBoardAlarms?: (alarms: Alarm[]) => Promise<boolean>;
  }
}

export function BoardAlarmSync() {
  const { t } = useTranslation();
  const { getToken } = useClient();
  const [blocked, setBlocked] = useState(false);
  useEffect(() => {
    const sync = window.syncBoardAlarms;
    if (!sync) return;
    let serial = 0;
    async function refresh() {
      const n = ++serial;
      try {
        const page = await readBoard<Alarm>(getToken(), "alarms");
        if (serial === n && sync) setBlocked(!(await sync(page.items)));
      } catch (e) {
        if (e instanceof Error && /owner_required|Unauthorized/.test(e.message))
          await sync?.([]);
      }
    }
    const onBoardChange = (event: Event) => {
      if (matchesBoardChange("alarms", event)) void refresh();
    };
    void refresh();
    const timer = setInterval(refresh, 30000);
    const events = ["nanobot-native-resume", "online"];
    window.addEventListener("board-change", onBoardChange);
    events.forEach((e) => window.addEventListener(e, refresh));
    return () => {
      serial++;
      clearInterval(timer);
      window.removeEventListener("board-change", onBoardChange);
      events.forEach((e) => window.removeEventListener(e, refresh));
    };
  }, [getToken]);
  return blocked ? (
    <div role="status" className="text-xs">
      {t("board.notificationsBlocked", {
        defaultValue: "Check notification access. Reminder alerts are unavailable.",
      })}
    </div>
  ) : null;
}
