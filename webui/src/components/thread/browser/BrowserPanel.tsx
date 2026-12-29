import { ArrowLeft, ArrowRight, Hand, Loader2, RotateCw, X } from "lucide-react";
import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { useTranslation } from "react-i18next";

import { useBrowserFrame } from "@/components/thread/ComputerUseLiveView";
import { InspectorTabFrame } from "@/components/thread/InspectorTabFrame";
import { Button } from "@/components/ui/button";
import { desktopBrowserApi, type DesktopBrowserEvent } from "@/lib/desktop-host";
import type { BrowserViewState } from "@/lib/types";

import { normalizeAddress } from "./placement";
import { useBrowserPlacement } from "./useBrowserPlacement";

interface BrowserPanelProps {
  sessionKey: string;
  /** The gateway's last report of this page; the desktop app's live events refine it. */
  view: BrowserViewState;
  /** The panel is docked beside the chat (not the narrow-window modal). */
  docked: boolean;
  embedded?: boolean;
  preview?: boolean;
  onPreviewChange?: (preview: boolean) => void;
  /** This tab is the selected one and the panel is open. */
  visible: boolean;
  onClose: () => void;
}

/** The page the agent browses, shown by the desktop app in a native view over this panel. */
export function BrowserPanel({
  sessionKey, view, docked, embedded, visible, preview, onPreviewChange, onClose,
}: BrowserPanelProps) {
  const { t } = useTranslation();
  const api = useMemo(() => desktopBrowserApi(), []);
  const [live, setLive] = useState<DesktopBrowserEvent | null>(null);
  const [draft, setDraft] = useState<string | null>(null);
  const [still, setStill] = useState<string | null>(null);
  const placeholderRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!api) return undefined;
    return api.onEvent((event) => {
      if (event.session_key !== sessionKey || event.view_id !== view.view_id) return;
      if (!event.closed && event.still !== undefined) setStill(event.still);
      setLive(event);
    });
  }, [api, sessionKey, view.view_id]);

  const current = live && !live.closed ? live : null;
  const url = current?.url ?? view.url;
  const title = current?.title ?? view.title;
  const loading = current?.loading ?? view.loading;
  const canGoBack = current?.can_go_back ?? view.can_go_back;
  const canGoForward = current?.can_go_forward ?? view.can_go_forward;
  const userControl = current?.user_control ?? view.user_control;
  const crashed = current?.crashed ?? view.crashed;
  const closed = live?.closed === true;

  // In preview the page stays at the agent's size, even when the panel fills the window.
  const usable = (docked || !!onPreviewChange) && !closed && !crashed;
  const placed = !preview && visible && usable;
  const frame = useBrowserFrame(view.view_id, sessionKey, !!preview && visible && usable);
  const { covered } = useBrowserPlacement(placeholderRef, api, sessionKey, placed);

  const navigate = (action: "back" | "forward" | "reload" | "stop") => {
    api?.navigate({ session_key: sessionKey, action });
  };
  const submit = (event: FormEvent) => {
    event.preventDefault();
    const address = normalizeAddress(draft ?? "");
    setDraft(null);
    if (address) api?.navigate({ session_key: sessionKey, action: "go", url: address });
  };

  const iconButton = "h-7 w-7 shrink-0 rounded-md text-muted-foreground hover:text-foreground";
  const heading = t("thread.browser.title", "Browser");
  return (
    <InspectorTabFrame
      title={heading}
      closeLabel={t("thread.browser.close", "Close browser")}
      modal={!docked && !embedded}
      visible={visible}
      onClose={onClose}
    >
      <div className="flex min-h-0 min-w-0 flex-1 flex-col" data-testid="browser-panel">
        <div className="flex shrink-0 items-center gap-1 border-b border-border/60 px-2 py-1.5">
          <Button
            type="button" variant="ghost" size="icon" className={iconButton}
            aria-label={t("thread.browser.back", "Back")}
            disabled={!usable || !canGoBack} onClick={() => navigate("back")}
          >
            <ArrowLeft className="size-4" aria-hidden />
          </Button>
          <Button
            type="button" variant="ghost" size="icon" className={iconButton}
            aria-label={t("thread.browser.forward", "Forward")}
            disabled={!usable || !canGoForward} onClick={() => navigate("forward")}
          >
            <ArrowRight className="size-4" aria-hidden />
          </Button>
          <Button
            type="button" variant="ghost" size="icon" className={iconButton}
            aria-label={loading ? t("thread.browser.stop", "Stop loading") : t("thread.browser.reload", "Reload")}
            disabled={!usable}
            onClick={() => navigate(loading ? "stop" : "reload")}
          >
            {loading ? <X className="size-4" aria-hidden /> : <RotateCw className="size-4" aria-hidden />}
          </Button>
          <form className="min-w-0 flex-1" onSubmit={submit}>
            <input
              type="text"
              inputMode="url"
              spellCheck={false}
              autoCapitalize="off"
              autoCorrect="off"
              aria-label={t("thread.browser.address", "Address")}
              title={title || undefined}
              disabled={!usable}
              value={draft ?? url}
              onChange={(event) => setDraft(event.target.value)}
              onFocus={(event) => event.currentTarget.select()}
              onBlur={() => setDraft(null)}
              onKeyDown={(event) => { if (event.key === "Escape") setDraft(null); }}
              className="h-7 w-full rounded-md border border-border/60 bg-muted/30 px-2 text-[12px] text-foreground outline-none focus-visible:ring-2 focus-visible:ring-ring"
            />
          </form>
          {loading ? <Loader2 className="size-3.5 shrink-0 animate-spin text-muted-foreground" aria-hidden /> : null}
          {onPreviewChange ? (
            <Button
              type="button"
              variant="outline"
              size="sm"
              className="h-7 shrink-0 rounded-md px-2 text-[12px]"
              disabled={!usable}
              onClick={() => onPreviewChange(!preview)}
            >
              {preview
                ? t("thread.browser.use", "Use browser")
                : t("thread.browser.preview", "Preview")}
            </Button>
          ) : null}
          <Button
            type="button"
            variant={userControl ? "default" : "ghost"}
            size="sm"
            className="h-7 shrink-0 gap-1.5 rounded-md px-2 text-[12px]"
            aria-pressed={userControl}
            disabled={!usable && !userControl}
            onClick={() => {
              if (preview && !userControl) onPreviewChange?.(false);
              api?.takeControl({ session_key: sessionKey, held: !userControl });
            }}
          >
            <Hand className="size-3.5" aria-hidden />
            {userControl
              ? t("thread.browser.handBack", "Hand back")
              : t("thread.browser.takeOver", "Take over")}
          </Button>
        </div>
        {userControl ? (
          <div
            role="status"
            className="shrink-0 border-b border-border/60 bg-muted/40 px-3 py-1 text-[12px] text-muted-foreground"
          >
            {t("thread.browser.paused", "You are in control. The agent is paused until you hand back.")}
          </div>
        ) : null}
        <div
          ref={placeholderRef}
          data-testid="browser-view-placeholder"
          className="relative min-h-0 flex-1 bg-muted/20"
        >
          {covered && still ? (
            <img src={still} alt="" className="absolute inset-0 size-full object-contain" />
          ) : null}
          {preview && usable ? (
            <div className="absolute inset-0 flex items-center justify-center text-sm text-muted-foreground">
              {frame ? (
                <img src={frame} alt={title || url} draggable={false} className="size-full object-contain" />
              ) : t("thread.computerUse.noFrame")}
            </div>
          ) : !usable ? (
            <div className="absolute inset-0 flex items-center justify-center p-6 text-center text-sm text-muted-foreground">
              {closed
                ? t("thread.browser.closed", "This page was closed.")
                : crashed
                  ? t("thread.browser.crashed", "This page crashed. The agent can open it again.")
                  : t("thread.browser.widen", "Widen the window to see the browser.")}
            </div>
          ) : null}
        </div>
      </div>
    </InspectorTabFrame>
  );
}
