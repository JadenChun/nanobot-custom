import { X } from "lucide-react";
import { useCallback, useId, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { useTranslation } from "react-i18next";

import { Sheet, SheetContent, SheetDescription, SheetTitle } from "@/components/ui/sheet";
import { useMobileBack } from "@/hooks/useMobileBack";
import { cn } from "@/lib/utils";
import type { InspectorTabKey } from "./inspector-tabs";
import type { InspectorTab } from "./ThreadInspector";

export interface MobileTabs {
  tabs: InspectorTab[];
  selected: InspectorTabKey | null;
  onSelect: (key: InspectorTabKey | null) => void;
  onClose: (key: InspectorTabKey) => void;
  onBack: () => void;
}

interface Props {
  open: boolean;
  title?: string;
  onDismiss: () => void;
  workspace?: MobileTabs;
  children: ReactNode;
}

export function MobileInspectorWorkspace({ open, title, onDismiss, workspace, children }: Props) {
  const { t } = useTranslation();
  const id = useId();
  const titleRef = useRef<HTMLHeadingElement>(null);
  const strip = useRef<HTMLDivElement>(null);
  const selected = workspace?.selected ?? null;
  const tabs = [
    { key: null, label: t("settings.nav.overview"), content: children },
    ...(workspace?.tabs ?? []),
  ];

  // Radix unmounts the sheet on dismissal. Keep a stable portal target for the
  // panels so editor state and scroll containers survive a return to chat.
  const [host] = useState(() => {
    const element = document.createElement("div");
    element.className = "flex min-h-0 min-w-0 flex-1 flex-col";
    return element;
  });
  // Browsers can discard nested scroll offsets when a subtree is detached.
  const offsets = useRef(new Map<Element, [number, number]>());
  const restore = useCallback(() => {
    for (const [element, [left, top]] of offsets.current) {
      if (!host.contains(element)) offsets.current.delete(element);
      else if (element.clientHeight) {
        element.scrollLeft = left;
        element.scrollTop = top;
      }
    }
    const current = strip.current?.querySelector('[aria-selected="true"]');
    current?.parentElement?.scrollIntoView?.({ block: "nearest", inline: "nearest" });
  }, [host]);
  const attach = useCallback((node: HTMLDivElement | null) => {
    if (node) {
      node.appendChild(host);
      restore();
    } else host.remove();
  }, [host, restore]);

  useMobileBack(() => {
    if (workspace) workspace.onBack();
    else onDismiss();
    return true;
  }, open);

  useLayoutEffect(() => {
    if (open) restore();
  }, [open, selected, tabs.length, restore]);

  const activate = (index: number) => {
    workspace?.onSelect(tabs[index].key);
    strip.current?.querySelectorAll<HTMLButtonElement>('[role="tab"]')[index]?.focus();
  };

  const closeTab = (key: InspectorTabKey) => {
    workspace?.onClose(key);
    requestAnimationFrame(() => {
      strip.current?.querySelector<HTMLButtonElement>('[aria-selected="true"]')?.focus();
    });
  };

  const buttons = tabs.map(({ key, label }, index) => (
    <div key={key ?? "overview"} role="presentation"
      className={cn("flex shrink-0 items-center border-b-2",
        key ? "max-w-full" : "max-w-[40%]",
        selected === key ? "border-foreground text-foreground" : "border-transparent text-muted-foreground")}>
      <button type="button" role="tab" aria-selected={selected === key}
        id={id + "-tab-" + index} aria-controls={id + "-panel-" + index}
        tabIndex={selected === key ? 0 : -1} title={label}
        className={cn("min-h-11 min-w-0 truncate ps-2 text-[13px] font-medium focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring", (!key || key !== selected) && "pe-2")}
        onClick={() => activate(index)}
        onKeyDown={event => {
          const direction = getComputedStyle(event.currentTarget).direction === "rtl" ? -1 : 1;
          switch (event.key) {
            case "ArrowLeft": activate((index - direction + tabs.length) % tabs.length); break;
            case "ArrowRight": activate((index + direction + tabs.length) % tabs.length); break;
            case "Home": activate(0); break;
            case "End": activate(tabs.length - 1); break;
            case "Delete": if (key) closeTab(key); break;
            default: return;
          }
          event.preventDefault();
        }}>
        {label}
      </button>
      {key && key === selected && (
        <button type="button" aria-label={t("common.close") + " " + label}
          className="flex size-11 shrink-0 items-center justify-center rounded-lg text-muted-foreground hover:bg-muted"
          onClick={() => closeTab(key)}>
          <X className="size-3.5" aria-hidden />
        </button>
      )}
    </div>
  ));

  return (
    <>
      <Sheet open={open} onOpenChange={next => { if (!next) onDismiss(); }}>
        <SheetContent
          side="right"
          showCloseButton={false}
          data-testid="session-summary-menu"
          onOpenAutoFocus={event => {
            event.preventDefault();
            titleRef.current?.focus({ preventScroll: true });
          }}
          onInteractOutside={event => {
            if (host.contains(event.target as Node)) event.preventDefault();
          }}
          className={cn(
            "w-full gap-0 sm:max-w-none",
            "pt-[env(safe-area-inset-top)] pb-[env(safe-area-inset-bottom)]",
            "pl-[env(safe-area-inset-left)] pr-[env(safe-area-inset-right)]",
          )}
        >
          <div className="flex shrink-0 items-center justify-between gap-2 py-1.5 pe-2 ps-5">
            <div className="min-w-0">
              <SheetTitle ref={titleRef} tabIndex={-1} className="truncate text-base font-semibold outline-none">
                {t("thread.sessionInfo.title")}
              </SheetTitle>
              <SheetDescription className={title ? "truncate text-[13px]" : "sr-only"}>
                {title || t("thread.header.sessionInfo")}
              </SheetDescription>
            </div>
            <button type="button" onClick={onDismiss} aria-label={t("common.close")}
              className="flex size-11 shrink-0 items-center justify-center rounded-lg text-muted-foreground hover:bg-muted">
              <X className="size-5" aria-hidden />
            </button>
          </div>
          <div ref={strip} role="tablist" aria-label={t("thread.header.sessionInfo")}
            className="flex shrink-0 border-b border-border/60 px-1.5">
            {buttons[0]}
            <div role="presentation" className="scrollbar-none flex min-w-0 overflow-x-auto overscroll-x-contain">
              {buttons.slice(1)}
            </div>
          </div>
          <div ref={attach} className="flex min-h-0 min-w-0 flex-1 flex-col" />
        </SheetContent>
      </Sheet>
      {createPortal(tabs.map(({ key, content }, index) => (
        <div key={key ?? "overview"} role="tabpanel" id={id + "-panel-" + index}
          onScrollCapture={event => {
            const element = event.target;
            if (open && selected === key && element instanceof Element && element.clientHeight
              && event.currentTarget.contains(element)) {
              offsets.current.set(element, [element.scrollLeft, element.scrollTop]);
            }
          }}
          aria-labelledby={id + "-tab-" + index} hidden={key !== selected}
          className={key === selected ? "flex min-h-0 min-w-0 flex-1 flex-col" : "hidden"}>
          {content}
        </div>
      )), host)}
    </>
  );
}
