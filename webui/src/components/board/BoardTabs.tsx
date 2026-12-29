import { Bell, Folder, StickyNote } from "lucide-react";
import { useEffect, useLayoutEffect, useState, type RefObject } from "react";
import { useTranslation } from "react-i18next";

export type BoardTab = "projects" | "reminders" | "notes";

function linkedTab(): BoardTab | undefined {
  const query = new URLSearchParams(location.hash.split("?")[1]);
  if (query.get("notes")) return "notes";
  if (query.get("reminders") || query.get("history")) return "reminders";
}

export function useBoardTabs(
  container: RefObject<HTMLDivElement>, board: boolean, showProjects: boolean,
) {
  const [selected, setSelected] = useState<BoardTab>(() => linkedTab() ?? "projects");
  const [compact, setCompact] = useState(true);

  useLayoutEffect(() => {
    const el = container.current;
    if (!board || !el) return;
    // Measure the space left by the sidebar. Ignore hidden desktop windows.
    const measure = () => {
      if (el.clientWidth) setCompact(el.clientWidth < (showProjects ? 1024 : 672));
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => observer.disconnect();
  }, [board, container, showProjects]);

  useEffect(() => {
    if (!board) return;
    const followLink = () => {
      const tab = linkedTab();
      if (tab) setSelected(tab);
    };
    followLink();
    window.addEventListener("hashchange", followLink);
    return () => window.removeEventListener("hashchange", followLink);
  }, [board]);

  const current = !showProjects && selected === "projects" ? "reminders" : selected;
  return { tab: board && compact ? current : undefined, setSelected };
}

export function panelProps(tab: BoardTab | undefined, id: BoardTab) {
  if (!tab) return;
  return {
    id: "panel-" + id,
    role: "tabpanel",
    "aria-labelledby": "tab-" + id,
    hidden: tab !== id,
  };
}

export function BoardTabs({ tab, showProjects, onChange }: {
  tab: BoardTab;
  showProjects: boolean;
  onChange: (tab: BoardTab) => void;
}) {
  const { t } = useTranslation();
  const tabs = [
    { id: "projects", label: t("projects.title"), Icon: Folder },
    { id: "reminders", label: t("board.reminders"), Icon: Bell },
    { id: "notes", label: t("board.notes"), Icon: StickyNote },
  ] as const;
  const visible = showProjects ? tabs : tabs.slice(1);
  return (
    <div role="tablist" aria-label={t("board.title")}
      className="flex shrink-0 border-b border-border px-2">
      {visible.map(({ id, label, Icon }, i) => (
        <button key={id} type="button" role="tab" id={"tab-" + id}
          aria-controls={"panel-" + id} aria-selected={tab === id}
          tabIndex={tab === id ? 0 : -1}
          className="flex min-h-11 min-w-0 flex-1 flex-col items-center justify-center gap-1 border-b-2 border-transparent px-1 py-2 text-xs font-medium text-muted-foreground [overflow-wrap:anywhere] hover:bg-muted/60 focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring aria-selected:border-foreground aria-selected:text-foreground sm:flex-row sm:gap-2 sm:text-sm"
          onClick={() => onChange(id)}
          onKeyDown={(event) => {
            const count = visible.length;
            let next;
            switch (event.key) {
              case "ArrowLeft": next = (i + count - 1) % count; break;
              case "ArrowRight": next = (i + 1) % count; break;
              case "Home": next = 0; break;
              case "End": next = count - 1; break;
              default: return;
            }
            event.preventDefault();
            onChange(visible[next].id);
            document.getElementById("tab-" + visible[next].id)?.focus();
          }}>
          <Icon className="size-4 shrink-0" aria-hidden />{label}
        </button>
      ))}
    </div>
  );
}
