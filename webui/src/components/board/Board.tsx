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
const link =
  "touch-target rounded-md px-2 py-1 text-xs text-muted-foreground hover:bg-accent hover:text-foreground";
const field =
  "min-w-0 w-full resize-none rounded bg-transparent px-1 outline-none focus:ring-1 focus:ring-ring";
const changed = () => window.dispatchEvent(new Event("board-change"));

function useList<T extends Item>(kind: string, active: boolean, session = "") {
  const { getToken } = useClient();
  const [rows, setRows] = useState<T[]>([]);
  const [limit, setLimit] = useState(kind === "notes" ? 2 : 3);
  const [more, setMore] = useState(false);
  const [error, setError] = useState(false);
  const [ready, setReady] = useState(false);
  useEffect(() => {
    if (!active) return;
    let serial = 0;
    let scrolled = "";
    async function load() {
      const n = ++serial;
      try {
        const result: T[] = [];
        let more = true;
        const target = new URLSearchParams(location.hash.split("?")[1]).get(
          kind,
        );
        while (
          more &&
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
          more = page.more && page.items.length > 0;
        }
        const count = Math.max(
          limit,
          result.findIndex((x) => x.id === target) + 1,
        );
        setRows(result.slice(0, count));
        setMore(more || result.length > count);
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
    const events = [
      "focus",
      "nanobot-native-resume",
      "board-change",
      "hashchange",
      "nanobot:desktop-show",
    ];
    events.forEach((e) => window.addEventListener(e, load));
    return () => {
      serial++;
      clearInterval(timer);
      events.forEach((e) => window.removeEventListener(e, load));
    };
  }, [active, getToken, kind, limit, session]);
  return {
    rows,
    ready,
    footer: (
      <>
        {error && (
          <button className={link} onClick={changed}>
            Could not refresh. Retry
          </button>
        )}
        {more && (
          <button className={link} onClick={() => setLimit((n) => n + 10)}>
            Show more
          </button>
        )}
      </>
    ),
  };
}

function NoteEditor({
  note,
  onCreated,
}: {
  note: Note;
  onCreated?: (n: Note) => void;
}) {
  const { client } = useClient();
  const [draft, setDraft] = useState(note);
  const [editing, setEditing] = useState(!note.id);
  const [issue, setIssue] = useState("");
  const latest = useRef(note);
  const saved = useRef(note);
  const pending = useRef<{ value: Note; op: string } | null>(null);
  const busy = useRef(false);
  const timer = useRef<ReturnType<typeof setTimeout>>();
  const [dirty, setDirty] = useState(false);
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
      if (saved.current.id) setIssue("A note needs a title or text.");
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
      setIssue("");
      if (latest.current === value) {
        latest.current = updated;
        setDraft(updated);
        setDirty(false);
        onCreated?.(updated);
        changed();
      } else {
        timer.current = setTimeout(save, 0);
      }
    } catch (e) {
      setIssue(e instanceof Error ? e.message : "Could not save.");
      if (/conflict|Invalid|missing/i.test(String(e))) pending.current = null;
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
  return (
    <article
      id={note.id}
      className="min-w-0 rounded-lg border border-border/70 p-3"
      onBlur={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget)) {
          setEditing(false);
          void save();
        }
      }}
    >
      <div className="flex items-center">
        <input
          aria-label="Note title"
          className={field + " text-sm font-semibold"}
          maxLength={200}
          placeholder="Title"
          value={draft.title}
          onChange={(e) => edit({ title: e.target.value })}
        />
        <button
          className={link}
          aria-pressed={draft.pinned}
          onClick={() => edit({ pinned: !draft.pinned })}
        >
          {draft.pinned ? "Unpin" : "Pin"}
        </button>
      </div>
      {editing ? (
        <textarea
          autoFocus
          aria-label="Note text"
          className={field + " text-sm leading-6"}
          rows={Math.min(16, Math.max(3, lines.length))}
          placeholder="Write a note…"
          maxLength={16000}
          value={draft.body}
          onChange={(e) => edit({ body: e.target.value })}
        />
      ) : (
        <div
          role="button"
          tabIndex={0}
          aria-label="Edit note text"
          className="min-h-12 cursor-text break-words px-1 text-sm"
          onClick={() => setEditing(true)}
          onKeyDown={(e) => {
            if (e.key === "Enter") setEditing(true);
          }}
        >
          {lines.map((line, i) => {
            const task = /^\s*[-*] \[([ xX])\] (.*)/.exec(line);
            return task ? (
              <label
                key={i}
                onClick={(event) => event.stopPropagation()}
                className="flex items-center gap-2 break-words text-sm"
              >
                <input
                  type="checkbox"
                  checked={task[1] !== " "}
                  onChange={(e) => {
                    lines[i] = line.replace(
                      /\[[ xX]\]/,
                      e.target.checked ? "[x]" : "[ ]",
                    );
                    edit({ body: lines.join("\n") });
                  }}
                />
                {task[2]}
              </label>
            ) : (
              <MarkdownText key={i}>{line || " "}</MarkdownText>
            );
          })}
        </div>
      )}
      {issue ? (
        <div role="alert" className="text-xs">
          {issue}
          {note.revision > saved.current.revision ? (
            <>
              <pre className="whitespace-pre-wrap">
                Saved version — {note.title}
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
                Use saved version
              </button>
              <button
                className={link}
                onClick={() => {
                  saved.current = note;
                  pending.current = null;
                  void save();
                }}
              >
                Save my version
              </button>
            </>
          ) : (
            <button className={link} onClick={() => void save()}>
              Retry
            </button>
          )}
        </div>
      ) : (
        dirty && (
          <span className="text-xs text-muted-foreground">Unsaved changes</span>
        )
      )}
    </article>
  );
}

function Notes({ active }: { active: boolean }) {
  const { t } = useTranslation();
  const { rows, footer } = useList<Note>("notes", active);
  const [newNote, setNewNote] = useState<Note | null>(null);
  const [held, setHeld] = useState<Note[]>([]);
  const visible = rows.slice();
  for (const n of held)
    if (!visible.some((row) => row.id === n.id)) visible.push(n);
  const draftKey = useRef(crypto.randomUUID());
  const keys = useRef(new Map<string, string>());
  return (
    <section className="mb-6" aria-labelledby="board-notes">
      <div className="mb-2 flex items-center justify-between">
        <h2 id="board-notes" className="text-[15px] font-semibold">
          {t("board.notes")}
        </h2>
        <button
          className={link}
          onClick={() => {
            if (!newNote || window.confirm("Discard this draft?"))
              setNewNote(
                newNote
                  ? null
                  : { id: "", revision: 0, body: "", title: "", pinned: false },
              );
          }}
        >
          {newNote ? "Close draft" : "+ New note"}
        </button>
      </div>
      <div className="grid gap-3 sm:grid-cols-2">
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
          />
        ))}
      </div>
      {footer}
    </section>
  );
}

function ReminderRow({ r }: { r: Reminder }) {
  const { client } = useClient();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [edit, setEdit] = useState<string | null>(null);
  const interval = r.schedule.kind === "every";
  const recurring = r.schedule.kind !== "at";
  async function change(action: string, params: Record<string, unknown> = {}) {
    const op = crypto.randomUUID();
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
      setEdit(null);
      setError("");
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
      changed();
    }
  }
  const overdue = r.due <= Date.now() && r.state === "active";
  return (
    <div
      id={r.id}
      className="flex items-start gap-2 border-b border-border/60 py-2 text-sm"
    >
      {r.state === "active" && (
        <button
          aria-label={"Complete " + r.text}
          disabled={busy}
          className="touch-target text-lg"
          onClick={() => change("complete")}
        >
          ○
        </button>
      )}
      <details className="min-w-0 flex-1">
        <summary className="flex cursor-pointer flex-wrap items-center justify-between gap-1 py-1">
          <span className="break-words [overflow-wrap:anywhere]">{r.text}</span>
          <span
            className={
              overdue
                ? "text-xs text-destructive"
                : "text-xs text-muted-foreground"
            }
          >
            {overdue ? "Overdue · " : ""}
            {new Date(r.due).toLocaleString()}
            {recurring ? " ↻" : ""}
          </span>
        </summary>
        {r.source && (
          <a
            className={link}
            href={"#/chat/" + encodeURIComponent(r.source.key)}
          >
            Open chat
          </a>
        )}
        {r.note_id && (
          <a className={link} href={"#/projects?notes=" + r.note_id}>
            Open note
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
              Snooze 10 min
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
              Reschedule
            </button>
            {edit !== null && (
              <form
                className="flex w-full flex-wrap items-center gap-1"
                onSubmit={(event) => {
                  event.preventDefault();
                  void change(
                    "reschedule",
                    interval
                      ? { every_seconds: Number(edit), tz: r.schedule.tz }
                      : recurring
                        ? { cron_expr: edit, tz: r.schedule.tz }
                        : { at: new Date(edit).toISOString() },
                  );
                }}
              >
                <label className="min-w-0 flex-1 text-xs">
                  {interval
                    ? "Interval in seconds"
                    : recurring
                      ? "Cron schedule in " + r.schedule.tz
                      : "Local date and time"}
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
                    value={edit}
                    onChange={(event) => setEdit(event.target.value)}
                  />
                </label>
                <button className={link}>Save</button>
                <button
                  className={link}
                  type="button"
                  onClick={() => setEdit(null)}
                >
                  Discard
                </button>
              </form>
            )}
            <button
              className={link}
              onClick={() => {
                if (
                  window.confirm(
                    recurring
                      ? "Cancel the whole series?"
                      : "Cancel this reminder?",
                  )
                )
                  void change("cancel");
              }}
            >
              Cancel{recurring ? " series" : ""}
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

export function BoardSections({ active }: { active: boolean }) {
  const { t } = useTranslation();
  const [history, setHistory] = useState(false);
  const list = useList<Reminder>(history ? "history" : "reminders", active);
  return (
    <>
      <section className="mb-6" aria-labelledby="board-reminders">
        <div className="flex items-center justify-between">
          <h2 id="board-reminders" className="text-[15px] font-semibold">
            {t("board.reminders")}
          </h2>
          <button className={link} onClick={() => setHistory(!history)}>
            {history ? "Upcoming" : "History"}
          </button>
        </div>
        {list.rows.map((r) => (
          <ReminderRow r={r} key={r.id} />
        ))}
        {list.ready && !list.rows.length && (
          <p className="text-sm text-muted-foreground">No reminders</p>
        )}
        {list.footer}
      </section>
      <Notes active={active} />
    </>
  );
}

export function BoardNotices({ session }: { session: string }) {
  const list = useList<Reminder>("notices", true, session);
  if (!list.rows.length) return null;
  return (
    <details
      className="mx-auto max-h-40 w-full max-w-[760px] overflow-auto px-4 text-sm"
      open
    >
      <summary className="cursor-pointer text-xs text-muted-foreground">
        Reminders
      </summary>
      {list.rows.map((r) => (
        <a
          className="block truncate"
          key={r.id}
          href={"#/projects?reminders=" + r.id}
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
    void refresh();
    const timer = setInterval(refresh, 30000);
    const events = ["board-change", "nanobot-native-resume", "online"];
    events.forEach((e) => window.addEventListener(e, refresh));
    return () => {
      serial++;
      clearInterval(timer);
      events.forEach((e) => window.removeEventListener(e, refresh));
    };
  }, [getToken]);
  return blocked ? (
    <div role="status" className="text-xs">
      Check notification access. Reminder alerts are unavailable.
    </div>
  ) : null;
}
