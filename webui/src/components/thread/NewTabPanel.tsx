import { ArrowRight, FilePen, Globe, Layers, Search, Terminal } from "lucide-react";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { useTranslation } from "react-i18next";

import { desktopBrowserApi } from "@/lib/desktop-host";

import { normalizeAddress } from "./browser/placement";
import type { InspectorTabKey } from "./inspector-tabs";

export function NewTabPanel({ sessionKey, visible, files, browserId, onSelect, onOpened }: {
  sessionKey: string;
  visible: boolean;
  files: string[];
  browserId: string | null;
  onSelect: (key: InspectorTabKey) => void;
  onOpened: (id: string) => void;
}) {
  const { t } = useTranslation();
  const input = useRef<HTMLInputElement>(null);
  const [query, setQuery] = useState("");
  const [addressOnly, setAddressOnly] = useState(false);
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState(false);
  const [opened, setOpened] = useState<string | null>(null);
  useEffect(() => {
    if (visible) input.current?.focus();
  }, [visible]);
  // The gateway can report the new page before or after the desktop reply.
  useEffect(() => {
    if (!opened) return;
    if (browserId === opened) {
      onOpened(opened);
      return;
    }
    const timer = window.setTimeout(() => {
      setBusy(false);
      setFailed(true);
      setOpened(null);
    }, 10000);
    return () => window.clearTimeout(timer);
  }, [browserId, opened, onOpened]);

  const text = query.trim();
  const matches = text && !addressOnly ? files.filter((path) => path.toLowerCase().includes(text.toLowerCase())).slice(0, 5) : [];
  // Never send a file search to a search provider.
  const address = normalizeAddress(text, false);
  const url = address && /^https?:\/\//i.test(address) ? address : null;
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (busy) return;
    if (matches[0]) return onSelect(`file:${matches[0]}`);
    if (!url || browserId) return;
    setBusy(true);
    try {
      const id = await desktopBrowserApi()?.open?.({ session_key: sessionKey, action: "go", url });
      if (id) {
        setOpened(id);
        return;
      }
    } catch {
      // The desktop bridge can disconnect while the page opens.
    }
    setFailed(true);
    setBusy(false);
  };
  const placeholder = browserId ? t("thread.newTab.files", "Search session files")
    : addressOnly ? t("thread.newTab.address", "Enter a URL")
    : t("thread.newTab.search", "Search session files or enter a URL");
  const actions = [
    { key: "changes", icon: FilePen, label: t("thread.sessionInfo.changes") },
    { key: "artifacts", icon: Layers, label: t("thread.sessionInfo.artifacts", "Artifacts") },
    { key: "processes", icon: Terminal, label: t("thread.sessionInfo.processes") },
    { key: "browser", icon: Globe, label: t("thread.browser.title", "Browser") },
  ] as const;

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-auto px-6 py-10">
      <div className="mx-auto my-auto w-full max-w-2xl pb-[12%]">
        <form onSubmit={submit} className="flex items-center gap-3 rounded-full bg-muted px-5 py-3 shadow-sm focus-within:ring-1 focus-within:ring-ring">
          {addressOnly && !browserId ? (
            <button type="button" aria-label={t("thread.newTab.files", "Search session files")}
              onClick={() => { setAddressOnly(false); input.current?.focus(); }}>
              <Globe className="size-4" aria-hidden />
            </button>
          ) : <Search className="size-4 shrink-0 text-muted-foreground" aria-hidden />}
          <input ref={input} value={query} placeholder={placeholder} aria-label={placeholder}
            disabled={busy} autoComplete="off" spellCheck={false}
            onChange={(event) => { setQuery(event.target.value); setFailed(false); }}
            className="min-w-0 flex-1 bg-transparent text-sm outline-none" />
          <button type="submit" aria-label={t("thread.newTab.open", "Open")} disabled={busy || (!matches.length && (!url || !!browserId))}
            className="rounded-full p-1 hover:bg-background disabled:opacity-30">
            <ArrowRight className="size-4" aria-hidden />
          </button>
        </form>
        {matches.map((path) => (
          <button type="button" key={path} onClick={() => onSelect(`file:${path}`)}
            className="mt-1 block w-full truncate rounded-lg px-4 py-2 text-start text-sm hover:bg-muted">{path}</button>
        ))}
        {failed && <p role="alert" className="mt-3 text-sm text-destructive">{t("thread.newTab.failed", "Kohaku could not open this address.")}</p>}
        {browserId && <p className="mt-3 text-sm text-muted-foreground">{t("thread.newTab.existing", "This chat already has a page. Select Browser to return to it.")}</p>}
        <h3 className="mb-4 mt-9 text-sm text-muted-foreground">{t("thread.newTab.open", "Open")}</h3>
        <div className="grid grid-cols-[repeat(auto-fit,minmax(112px,1fr))] gap-2">
          {actions.map(({ key, icon: Icon, label }) => (
            <button type="button" key={key} className="flex flex-col items-start gap-4 rounded-2xl bg-muted/60 p-4 text-sm hover:bg-muted"
              onClick={() => {
                if (key !== "browser" || browserId) return onSelect(key);
                setAddressOnly(true);
                input.current?.select();
              }}>
              <Icon className="size-4" aria-hidden />{label}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
