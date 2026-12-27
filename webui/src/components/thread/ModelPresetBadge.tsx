import {
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type KeyboardEvent,
  type PointerEvent,
} from "react";
import { Check, ChevronRight, Search, Sparkles } from "lucide-react";
import { useTranslation } from "react-i18next";

import {
  floatingItemClassName,
  floatingItemFocusClassName,
} from "@/components/ui/floating-surface";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { useLogoFallback } from "@/hooks/useLogoFallback";
import { inferProviderFromModelName, modelBrandKey, providerBrand } from "@/lib/provider-brand";
import { cn } from "@/lib/utils";

const pickerWidthClassName = "w-[min(20rem,calc(100vw-2rem))] sm:w-[min(21.5rem,calc(100vw-2rem))]";
const widePickerWidthClassName = "w-[min(22rem,calc(100vw-2rem))] sm:w-[min(26rem,calc(100vw-2rem))]";
const SEARCH_THRESHOLD = 5;
const LONG_PRESS_MS = 400;
const PRESS_SLOP_PX = 8;
const PILL_GAP_PX = 4;
const PILL_OFFSETS = [-2, -1, 0, 1, 2] as const;
const HANDOFF_THRESHOLD = 0.56;
const DOCK_MAX_SCALE = 1.08;
const DOCK_RADIUS = 1.5;
const SETTLE_MS = 200;

interface PresetGesture {
  active: boolean;
  baseIndex: number;
  latestY: number;
  pointerId: number;
  startY: number;
  step: number;
  target: HTMLElement;
  timer: ReturnType<typeof setTimeout> | null;
}

interface PresetMotion {
  index: number;
  remainder: number;
  settling: boolean;
}

function wrapIndex(index: number, length: number): number {
  return ((index % length) + length) % length;
}

function dockScale(distanceFromFocus: number): number {
  const distance = Math.abs(distanceFromFocus);
  if (distance >= DOCK_RADIUS) return 1;
  const influence = (1 + Math.cos(Math.PI * distance / DOCK_RADIUS)) / 2;
  return 1 + (DOCK_MAX_SCALE - 1) * influence;
}

function stepWithHysteresis(raw: number, current: number): number {
  let next = current;
  while (raw > next + HANDOFF_THRESHOLD) next += 1;
  while (raw < next - HANDOFF_THRESHOLD) next -= 1;
  return next;
}

function preventTouchScroll(event: TouchEvent) {
  if (event.cancelable) event.preventDefault();
}

export function compactModelName(model?: string | null): string | null {
  const value = model?.trim();
  if (!value) return null;
  return value.split("/").at(-1) || value;
}

export interface ModelPresetOption {
  name: string;
  model?: string | null;
  provider?: string | null;
  defaultReasoningEffort?: string | null;
  reasoningEffortOptions?: string[];
}

export interface ModelReasoningControl {
  value: string | null;
  defaultValue: string | null;
  modelDefaultValue?: string | null;
  options: string[];
  pending: boolean;
  failed: boolean;
  onChange: (effort: string | null) => void;
}

interface ModelPresetBadgeProps {
  label: string;
  modelDetail?: string | null;
  modelPreset?: string | null;
  modelPresets?: ModelPresetOption[];
  onPresetChange?: (name: string, effort?: string | null) => void;
  reasoning?: ModelReasoningControl;
  onManageModels?: () => void;
  onRequestComposerFocus?: () => void;
  provider?: string | null;
  providerLabel?: string | null;
  needsSetup?: boolean;
  attentionRequest?: number;
  fallbackModelName?: string | null;
  isHero: boolean;
  onClick?: () => void;
}

export function ModelPresetBadge({
  label,
  modelDetail,
  modelPreset,
  modelPresets = [],
  onPresetChange,
  reasoning,
  onRequestComposerFocus,
  provider,
  providerLabel,
  needsSetup = false,
  attentionRequest = 0,
  fallbackModelName,
  isHero,
  onClick,
}: ModelPresetBadgeProps) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  const pickerTitleId = useId();
  const [modelQuery, setModelQuery] = useState("");
  const [submenu, setSubmenu] = useState<{
    name: string;
    rowTop: number;
    rowBottom: number;
    flipLeft: boolean;
    maxHeight: number;
  } | null>(null);
  const [submenuTop, setSubmenuTop] = useState<number>(0);
  const submenuCloseTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const popoverBodyRef = useRef<HTMLDivElement | null>(null);
  const submenuRef = useRef<HTMLDivElement | null>(null);
  const [motion, setMotion] = useState<PresetMotion | null>(null);
  const [motionWidth, setMotionWidth] = useState<number | null>(null);
  const gestureRef = useRef<PresetGesture | null>(null);
  const suppressClickRef = useRef(false);
  const activeName = modelPreset?.trim() || "";
  const listedIndex = modelPresets.findIndex((preset) => preset.name === activeName);
  const activePreset: ModelPresetOption = {
    ...(listedIndex >= 0 ? modelPresets[listedIndex] : undefined),
    name: activeName,
    model: modelDetail ?? modelPresets[listedIndex]?.model,
    provider: provider || modelPresets[listedIndex]?.provider,
  };
  const fallbackPreset = fallbackModelName
    ? modelPresets.find((preset) => preset.model?.trim() === fallbackModelName.trim())
    : undefined;
  const fallbackDisplayLabel = fallbackPreset?.name
    || fallbackModelName?.trim().split(/[/:]/).pop()
    || null;
  const displayLabel = fallbackDisplayLabel || label;
  const displayModelDetail = fallbackPreset
    ? fallbackPreset.model
    : fallbackModelName
      ? null
      : modelDetail;
  const displayProvider = fallbackPreset?.provider
    || (fallbackModelName ? inferProviderFromModelName(fallbackModelName) : provider);
  const presets = !activeName
    ? modelPresets
    : listedIndex < 0
      ? [activePreset, ...modelPresets]
      : modelPresets.map((preset, index) => index === listedIndex ? activePreset : preset);
  const opensSetup = Boolean(onClick);
  const canSwitch = !opensSetup && Boolean(onPresetChange) && activeName !== "" && presets.length > 1;
  const currentIndex = Math.max(0, presets.findIndex((preset) => preset.name === activeName));
  const showSearch = presets.length > SEARCH_THRESHOLD;
  const query = modelQuery.trim().toLowerCase();
  const filteredPresets = query
    ? presets.filter((preset) =>
        preset.name.toLowerCase().includes(query)
        || (preset.model ?? "").toLowerCase().includes(query))
    : presets;
  const effortLabelFor = (effort: string) => t(`thread.composer.reasoningEfforts.${effort}`, {
    defaultValue: effortLabel(effort),
  });
  // A non-default effort is part of how the next turn will run, so the closed
  // pill names it next to the model.
  const activeEffortLabel = reasoning?.value ? effortLabelFor(reasoning.value) : null;
  const pillHeight = isHero ? 32 : 36;
  const pillStride = pillHeight + PILL_GAP_PX;
  const switchModelLabel = t("thread.composer.switchModel", {
    defaultValue: "Switch model for this chat",
  });

  const cancelSubmenuClose = () => {
    if (submenuCloseTimerRef.current) {
      clearTimeout(submenuCloseTimerRef.current);
      submenuCloseTimerRef.current = null;
    }
  };

  const scheduleSubmenuClose = () => {
    cancelSubmenuClose();
    submenuCloseTimerRef.current = setTimeout(() => {
      setSubmenu(null);
    }, 140);
  };

  const openSubmenuForRow = (name: string, rowEl: HTMLElement | null) => {
    cancelSubmenuClose();
    const container = popoverBodyRef.current;
    if (!container || !rowEl) {
      setSubmenu({ name, rowTop: 0, rowBottom: 32, flipLeft: false, maxHeight: 260 });
      setSubmenuTop(0);
      return;
    }
    const containerRect = container.getBoundingClientRect();
    const rowRect = rowEl.getBoundingClientRect();
    const viewportW = typeof window !== "undefined" ? window.innerWidth : 1280;
    const viewportH = typeof window !== "undefined" ? window.innerHeight : 800;
    const rowTop = Math.round(rowRect.top - containerRect.top);
    const rowBottom = Math.round(rowRect.bottom - containerRect.top);
    // Flip to the left when there isn't enough room on the right (common with align="end").
    const flipLeft = viewportW - containerRect.right < 168;
    const maxHeight = Math.max(120, Math.min(280, viewportH - 24));
    setSubmenu({ name, rowTop, rowBottom, flipLeft, maxHeight });
  };

  useLayoutEffect(() => {
    if (!submenu) return;
    const container = popoverBodyRef.current;
    const el = submenuRef.current;
    if (!container || !el) {
      setSubmenuTop(Math.max(0, submenu.rowTop));
      return;
    }
    const containerRect = container.getBoundingClientRect();
    const menuHeight = el.getBoundingClientRect().height || el.scrollHeight || 0;
    const viewportH = typeof window !== "undefined" ? window.innerHeight : 800;
    const margin = 12;

    // Align the first submenu option level with the hovered row (offset by submenu p-1 + border).
    // If it would clip the bottom edge, align the submenu's bottom edge with the row bottom
    // and clamp cleanly inside the viewport.
    let nextTop = submenu.rowTop - 5;
    if (containerRect.top + nextTop + menuHeight > viewportH - margin) {
      nextTop = submenu.rowBottom - menuHeight + 5;
    }
    const maxAllowedTop = viewportH - margin - menuHeight - containerRect.top;
    const minAllowedTop = margin - containerRect.top;
    nextTop = Math.min(nextTop, maxAllowedTop);
    nextTop = Math.max(nextTop, minAllowedTop);
    setSubmenuTop(Math.round(nextTop));
    const activeItem = el.querySelector<HTMLElement>('[role="menuitemradio"][aria-checked="true"]');
    activeItem?.scrollIntoView?.({ block: "nearest" });
  }, [submenu]);

  useEffect(() => cancelSubmenuClose, []);

  const selectPreset = (name: string, effort?: string | null) => {
    if (reasoning?.pending) return;
    cancelSubmenuClose();
    setSubmenu(null);
    setOpen(false);
    if (effort !== undefined) {
      if (name === activeName && reasoning) {
        reasoning.onChange(effort);
      } else {
        onPresetChange?.(name, effort);
      }
    } else if (name !== activeName) {
      onPresetChange?.(name);
    }
    requestAnimationFrame(() => onRequestComposerFocus?.());
  };

  const clearGesture = () => {
    const gesture = gestureRef.current;
    if (gesture?.timer) clearTimeout(gesture.timer);
    if (gesture?.active) gesture.target.removeEventListener("touchmove", preventTouchScroll);
    gestureRef.current = null;
  };

  const clearMotion = () => {
    setMotion(null);
    setMotionWidth(null);
  };

  useEffect(() => {
    if (!canSwitch) {
      clearGesture();
      clearMotion();
    }
    return clearGesture;
  }, [canSwitch]);

  useEffect(() => {
    if (!motion?.settling) return;
    const timer = setTimeout(clearMotion, SETTLE_MS + 80);
    return () => clearTimeout(timer);
  }, [motion?.settling]);

  const updateMotion = (gesture: PresetGesture, clientY: number) => {
    const raw = -(clientY - gesture.startY) / pillStride;
    gesture.step = stepWithHysteresis(raw, gesture.step);
    setMotion({
      index: gesture.baseIndex + gesture.step,
      remainder: raw - gesture.step,
      settling: false,
    });
  };

  const handlePointerDown = (event: PointerEvent<HTMLButtonElement>) => {
    if (!canSwitch || gestureRef.current || motion) return;
    if (event.pointerType === "mouse" && event.button !== 0) return;
    const gesture: PresetGesture = {
      active: false,
      baseIndex: currentIndex,
      latestY: event.clientY,
      pointerId: event.pointerId,
      startY: event.clientY,
      step: 0,
      target: event.currentTarget,
      timer: null,
    };
    gesture.timer = setTimeout(() => {
      if (gestureRef.current !== gesture) return;
      gesture.active = true;
      setMotionWidth(Math.round(gesture.target.getBoundingClientRect().width) || null);
      updateMotion(gesture, gesture.latestY);
      gesture.target.addEventListener("touchmove", preventTouchScroll, { passive: false });
      try {
        gesture.target.setPointerCapture(gesture.pointerId);
      } catch {
        // The pointer may already have ended.
      }
    }, LONG_PRESS_MS);
    gestureRef.current = gesture;
  };

  const handlePointerMove = (event: PointerEvent<HTMLButtonElement>) => {
    const gesture = gestureRef.current;
    if (!gesture || gesture.pointerId !== event.pointerId) return;
    gesture.latestY = event.clientY;
    if (!gesture.active) {
      if (Math.abs(event.clientY - gesture.startY) > PRESS_SLOP_PX) clearGesture();
      return;
    }
    event.preventDefault();
    updateMotion(gesture, event.clientY);
  };

  const finishGesture = (event: PointerEvent<HTMLButtonElement>, commit: boolean) => {
    const gesture = gestureRef.current;
    if (!gesture || gesture.pointerId !== event.pointerId) return;
    clearGesture();
    if (event.currentTarget.hasPointerCapture?.(gesture.pointerId)) {
      event.currentTarget.releasePointerCapture?.(gesture.pointerId);
    }
    if (!commit || !gesture.active) {
      clearMotion();
      return;
    }
    suppressClickRef.current = true;
    const selected = presets[wrapIndex(gesture.baseIndex + gesture.step, presets.length)];
    setMotion((current) => current && { ...current, remainder: 0, settling: true });
    if (selected && selected.name !== activeName) selectPreset(selected.name);
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLButtonElement>) => {
    const targetByKey: Record<string, number> = {
      ArrowUp: currentIndex - 1,
      ArrowDown: currentIndex + 1,
      Home: 0,
      End: presets.length - 1,
    };
    const target = targetByKey[event.key];
    if (target === undefined) return;
    event.preventDefault();
    const next = presets[wrapIndex(target, presets.length)];
    if (next?.name !== activeName) selectPreset(next.name);
  };

  const pill = (
    <PresetPill
      key={needsSetup ? attentionRequest : undefined}
      label={displayLabel}
      modelDetail={displayModelDetail}
      provider={displayProvider}
      providerLabel={fallbackModelName ? null : providerLabel}
      effortLabel={needsSetup || fallbackModelName ? null : activeEffortLabel}
      needsSetup={needsSetup}
      needsAttention={needsSetup && attentionRequest > 0}
      fallbackModelName={fallbackModelName}
      fallbackFromLabel={fallbackModelName ? label : null}
      isHero={isHero}
    />
  );

  if (!canSwitch && !reasoning) {
    const Container = opensSetup ? "button" : "span";
    return (
      <Container
        aria-label={fallbackModelName ? `${displayLabel} (fallback from ${label})` : label}
        type={opensSetup ? "button" : undefined}
        onClick={opensSetup ? onClick : undefined}
        className={cn(
          "thread-composer-model-badge group inline-flex w-fit min-w-0 max-w-[min(18rem,44vw)] appearance-none border-0 bg-transparent p-0 shadow-none",
          opensSetup && "cursor-pointer focus-visible:outline-none",
          isHero ? "h-8" : "h-9",
        )}
      >
        {pill}
      </Container>
    );
  }

  return (
    <Popover
      open={open}
      onOpenChange={(nextOpen) => {
        setOpen(nextOpen);
        if (!nextOpen) {
          cancelSubmenuClose();
          setSubmenu(null);
          requestAnimationFrame(() => onRequestComposerFocus?.());
        }
      }}
    >
      <PopoverTrigger asChild>
        <button
          type="button"
          data-switching={motion ? "true" : undefined}
          aria-label={label}
          aria-expanded={open}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerLeave={(event) => {
            const gesture = gestureRef.current;
            if (gesture && gesture.pointerId === event.pointerId && !gesture.active) clearGesture();
          }}
          onPointerUp={(event) => finishGesture(event, true)}
          onPointerCancel={(event) => finishGesture(event, false)}
          onLostPointerCapture={(event) => finishGesture(event, false)}
          onContextMenu={(event) => {
            if (gestureRef.current?.active) event.preventDefault();
          }}
          onDragStart={(event) => event.preventDefault()}
          onKeyDown={canSwitch ? handleKeyDown : undefined}
          onClickCapture={(event) => {
            if (!suppressClickRef.current) return;
            suppressClickRef.current = false;
            event.preventDefault();
            event.stopPropagation();
          }}
          style={{
            touchAction: "manipulation",
            width: motionWidth ? `${motionWidth}px` : undefined,
          }}
          className={cn(
            "thread-composer-model-badge group relative inline-flex w-fit min-w-0 max-w-[min(18rem,44vw)] cursor-pointer appearance-none border-0 bg-transparent p-0 shadow-none focus-visible:outline-none",
            motion && "z-10 cursor-grabbing",
            !motion && "cursor-grab",
            isHero ? "h-8" : "h-9",
          )}
        >
          {motion ? (
            <>
              <span data-testid="composer-model-pill-layout" className="invisible inline-flex h-full shrink-0" aria-hidden>
                {pill}
              </span>
              <span
                data-testid="composer-model-pill-viewport"
                className={cn(
                  "composer-model-pill-viewport pointer-events-none absolute -left-2 right-0 overflow-hidden bg-transparent",
                  isHero ? "-bottom-2.5 -top-2.5" : "-bottom-3 -top-3",
                )}
                aria-hidden
              >
                <span
                  data-testid="composer-model-pill-track"
                  data-settling={motion.settling ? "true" : undefined}
                  className="composer-model-pill-track ml-auto flex w-[calc(100%-0.5rem)] flex-col items-end gap-1 will-change-transform"
                  onTransitionEnd={(event) => {
                    if (motion.settling && event.currentTarget === event.target) clearMotion();
                  }}
                  style={{
                    paddingTop: isHero ? "10px" : "12px",
                    transform: `translate3d(0, ${-pillStride * (2 + motion.remainder)}px, 0)`,
                  }}
                >
                  {PILL_OFFSETS.map((offset) => {
                    const preset = presets[wrapIndex(motion.index + offset, presets.length)];
                    return (
                      <PresetPill
                        key={motion.index + offset}
                        label={preset.name}
                        modelDetail={preset.model}
                        provider={preset.provider}
                        isHero={isHero}
                        offset={offset}
                        scale={motion.settling ? 1 : dockScale(offset - motion.remainder)}
                      />
                    );
                  })}
                </span>
              </span>
            </>
          ) : pill}
        </button>
      </PopoverTrigger>
      <PopoverContent
        align="end"
        side="top"
        sideOffset={10}
        role="dialog"
        aria-label={switchModelLabel}
        onOpenAutoFocus={(event) => {
          event.preventDefault();
          const content = event.currentTarget;
          if (!(content instanceof HTMLElement)) return;
          if (showSearch) {
            content.querySelector<HTMLInputElement>('input[type="search"]')?.focus();
            return;
          }
          const selected = content.querySelector<HTMLElement>(
            '[role="option"][aria-selected="true"]',
          );
          selected?.focus();
        }}
        className={cn(
          reasoning && reasoning.options.length >= 5
            ? widePickerWidthClassName
            : pickerWidthClassName,
          "relative max-h-[var(--radix-popover-content-available-height)] origin-[var(--radix-popover-content-transform-origin)] overflow-visible p-1.5 data-[state=open]:animate-in data-[state=closed]:animate-out data-[state=closed]:fade-out-0 data-[state=open]:fade-in-0 data-[state=closed]:zoom-out-95 data-[state=open]:zoom-in-95 data-[state=closed]:slide-out-to-bottom-1 data-[state=open]:slide-in-from-bottom-1 duration-100 ease-out motion-reduce:animate-none",
        )}
      >
        <div ref={popoverBodyRef} className="relative">
          <h2 id={pickerTitleId} aria-hidden="true" className="px-2 pb-1 pt-0.5 text-[11.5px] font-medium text-muted-foreground/75">
            {t("thread.composer.modelHeading", { defaultValue: "Model" })}
          </h2>
          {showSearch ? (
            <label className="mb-1 flex items-center gap-2 rounded-lg bg-muted/40 px-2.5 py-1.5">
              <Search className="size-3.5 shrink-0 text-muted-foreground/65" strokeWidth={1.9} aria-hidden />
              <input
                type="search"
                value={modelQuery}
                onChange={(event) => {
                  setModelQuery(event.target.value);
                  setSubmenu(null);
                }}
                placeholder={t("thread.composer.searchModels", { defaultValue: "Search models" })}
                aria-label={t("thread.composer.searchModels", { defaultValue: "Search models" })}
                className="min-w-0 flex-1 bg-transparent text-[13px] text-foreground outline-none placeholder:text-muted-foreground/55"
              />
            </label>
          ) : null}
          <div
            role="listbox"
            aria-label={switchModelLabel}
            data-testid="model-picker-list"
            onScroll={() => setSubmenu(null)}
            className="max-h-[min(18rem,calc(var(--radix-popover-content-available-height)-5rem))] overflow-y-auto overscroll-contain scrollbar-thin scrollbar-track-transparent"
          >
            {filteredPresets.map((preset) => {
              const isActive = preset.name === activeName;
              const activeEffortOverride = isActive ? (reasoning?.value ?? null) : null;
              const activeDefaultEffort = isActive
                ? (reasoning?.defaultValue ?? reasoning?.modelDefaultValue ?? preset.defaultReasoningEffort ?? null)
                : (preset.defaultReasoningEffort ?? null);
              const activeEffortOptions = isActive && reasoning?.options?.length
                ? reasoning.options
                : preset.reasoningEffortOptions;
              const hasSubmenu = (activeEffortOptions?.length ?? 0) > 1;
              return (
                <PresetOption
                  key={preset.name}
                  preset={{
                    ...preset,
                    defaultReasoningEffort: activeDefaultEffort,
                    reasoningEffortOptions: activeEffortOptions,
                  }}
                  selected={isActive}
                  submenuOpen={submenu?.name === preset.name}
                  effortOverride={activeEffortOverride}
                  effortLabelFor={effortLabelFor}
                  onHoverStart={hasSubmenu ? (rowEl) => openSubmenuForRow(preset.name, rowEl) : () => scheduleSubmenuClose()}
                  onHoverEnd={hasSubmenu ? scheduleSubmenuClose : undefined}
                  onSelect={selectPreset}
                />
              );
            })}
          </div>
          {filteredPresets.length === 0 ? (
            <p className="px-2.5 py-2 text-xs text-muted-foreground">
              {t("thread.composer.noMatchingModels", { defaultValue: "No matching models" })}
            </p>
          ) : null}
          {reasoning ? (
            <ReasoningEffortPills
              key={activeName}
              control={reasoning}
              labelFor={effortLabelFor}
            />
          ) : null}
          {(() => {
            if (!submenu) return null;
            const target = filteredPresets.find((preset) => preset.name === submenu.name);
            if (!target) return null;
            const isTargetActive = target.name === activeName;
            const targetOptions = (
              isTargetActive && reasoning?.options?.length
                ? reasoning.options
                : target.reasoningEffortOptions
            )?.filter(Boolean) ?? [];
            if (targetOptions.length <= 1) return null;
            const targetDefault = isTargetActive
              ? (reasoning?.defaultValue ?? reasoning?.modelDefaultValue ?? target.defaultReasoningEffort ?? null)
              : (target.defaultReasoningEffort ?? null);
            const targetEffective = (isTargetActive ? reasoning?.value : null) ?? targetDefault;
            return (
              <div
                ref={submenuRef}
                data-testid={`model-picker-submenu-${target.name}`}
                role="menu"
                aria-label={`${target.name} effort`}
                onMouseEnter={cancelSubmenuClose}
                onMouseLeave={scheduleSubmenuClose}
                style={{ top: `${submenuTop}px`, maxHeight: `${submenu.maxHeight}px` }}
                className={cn(
                  "absolute z-50 min-w-[9.5rem] space-y-0.5 overflow-y-auto overscroll-contain rounded-xl border border-border/70 bg-popover p-1.5 text-popover-foreground shadow-none scrollbar-thin scrollbar-track-transparent",
                  submenu.flipLeft ? "right-full mr-1.5" : "left-full ml-1.5",
                )}
              >
                {targetOptions.map((effort) => {
                  const isCurrent = effort === targetEffective;
                  const isDefault = effort === targetDefault;
                  return (
                    <button
                      key={effort}
                      type="button"
                      role="menuitemradio"
                      aria-checked={isCurrent}
                      aria-label={`${target.name} ${effortLabel(effort)}`}
                      onClick={() => selectPreset(target.name, isDefault ? null : effort)}
                      className={cn(
                        "flex min-h-[30px] w-full cursor-pointer select-none items-center justify-between gap-4 rounded-lg px-2.5 py-1.5 text-left text-[13px] leading-tight outline-none transition-colors",
                        "hover:bg-foreground/[0.06] hover:text-foreground focus-visible:bg-foreground/[0.06] dark:hover:bg-white/[0.09] dark:focus-visible:bg-white/[0.09]",
                        isCurrent
                          ? "font-medium text-foreground"
                          : "font-normal text-foreground/75",
                      )}
                    >
                      <span>{effortLabelFor(effort)}</span>
                      {isCurrent ? <Check className="h-3.5 w-3.5 shrink-0 text-foreground/85" strokeWidth={2} aria-hidden /> : null}
                    </button>
                  );
                })}
              </div>
            );
          })()}
        </div>
      </PopoverContent>
    </Popover>
  );
}

interface ReasoningEffortPillsProps {
  control: ModelReasoningControl;
  labelFor: (effort: string) => string;
}

function ReasoningEffortPills({ control, labelFor }: ReasoningEffortPillsProps) {
  const { t } = useTranslation();
  const trackRef = useRef<HTMLDivElement | null>(null);
  const [scrollEdges, setScrollEdges] = useState<{ left: boolean; right: boolean }>({
    left: false,
    right: false,
  });
  const efforts = control.options;
  const modelDefault = control.modelDefaultValue;
  const presetDefault = control.defaultValue && efforts.includes(control.defaultValue)
    ? control.defaultValue : null;
  const inheritedEffort = presetDefault ?? (modelDefault && efforts.includes(modelDefault) ? modelDefault : null);
  const override = control.value && efforts.includes(control.value) ? control.value : null;
  const currentEffort = override ?? inheritedEffort;
  const committed = currentEffort === null ? -1 : efforts.indexOf(currentEffort);

  const updateScrollEdges = () => {
    const el = trackRef.current;
    if (!el) return;
    setScrollEdges({
      left: el.scrollLeft > 1,
      right: el.scrollLeft + el.clientWidth < el.scrollWidth - 1,
    });
  };

  useLayoutEffect(() => {
    const el = trackRef.current;
    if (!el) return;
    const selectedBtn = el.querySelector<HTMLElement>('[aria-pressed="true"]');
    selectedBtn?.scrollIntoView?.({ inline: "center", block: "nearest" });
    updateScrollEdges();
    const observer = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(updateScrollEdges);
    observer?.observe(el);
    return () => observer?.disconnect();
  }, [committed, efforts.length]);

  const commit = (index: number) => {
    if (index < 0 || index >= efforts.length) return;
    const effort = efforts[index];
    const next = effort === inheritedEffort ? null : effort;
    if (next !== override) control.onChange(next);
  };

  return (
    <div
      data-testid="reasoning-effort-pills"
      role="group"
      aria-label={t("settings.models.reasoningEffort", { defaultValue: "Reasoning effort" })}
      aria-busy={control.pending}
      className="mt-1.5 space-y-1 border-t border-border/50 px-2 pb-0.5 pt-2"
    >
      <div className="flex items-center justify-between gap-2.5">
        <span className="shrink-0 text-[11.5px] font-medium text-muted-foreground/80">
          {t("thread.composer.effortShort", { defaultValue: "Effort" })}
        </span>
        <div className="relative min-w-0 max-w-full">
          <div
            ref={trackRef}
            onScroll={updateScrollEdges}
            onWheel={(event) => {
              const el = event.currentTarget;
              if (el.scrollWidth <= el.clientWidth) return;
              if (Math.abs(event.deltaY) > Math.abs(event.deltaX)) {
                el.scrollLeft += event.deltaY;
                event.preventDefault();
                updateScrollEdges();
              }
            }}
            className="flex min-w-0 items-center gap-0.5 overflow-x-auto rounded-lg bg-muted/35 p-0.5 scrollbar-none"
          >
            {efforts.map((effort, index) => {
              const active = index === committed;
              return (
                <button
                  key={effort}
                  type="button"
                  aria-pressed={active}
                  disabled={control.pending}
                  onClick={() => commit(index)}
                  className={cn(
                    "min-h-[24px] shrink-0 whitespace-nowrap rounded-md px-2 text-[11.5px] transition-colors duration-150 motion-reduce:transition-none",
                    "focus-visible:outline focus-visible:outline-2 focus-visible:outline-ring/50 disabled:opacity-60",
                    active
                      ? "bg-background/95 font-medium text-foreground shadow-sm"
                      : "text-muted-foreground hover:text-foreground",
                  )}
                >
                  {effort === "xhigh" ? "XHigh" : labelFor(effort)}
                </button>
              );
            })}
          </div>
          {scrollEdges.left ? (
            <span
              aria-hidden="true"
              className="pointer-events-none absolute inset-y-0.5 left-0.5 w-4 rounded-l-md bg-gradient-to-r from-popover to-transparent"
            />
          ) : null}
          {scrollEdges.right ? (
            <span
              aria-hidden="true"
              className="pointer-events-none absolute inset-y-0.5 right-0.5 w-4 rounded-r-md bg-gradient-to-l from-popover to-transparent"
            />
          ) : null}
        </div>
      </div>
      {control.failed ? (
        <p role="status" className="px-0.5 text-[11px] text-red-500 dark:text-red-400">
          {t("thread.composer.reasoningEffortFailed", { defaultValue: "Could not update reasoning effort. Try again." })}
        </p>
      ) : null}
    </div>
  );
}

export function effortLabel(effort: string): string {
  return effort === "xhigh" ? "Extra high" : effort.charAt(0).toUpperCase() + effort.slice(1);
}

function PresetOption({
  preset,
  selected,
  submenuOpen = false,
  effortOverride = null,
  effortLabelFor,
  onHoverStart,
  onHoverEnd,
  onSelect,
}: {
  preset: ModelPresetOption;
  selected: boolean;
  submenuOpen?: boolean;
  effortOverride?: string | null;
  effortLabelFor?: (effort: string) => string;
  onHoverStart?: (rowEl: HTMLElement | null) => void;
  onHoverEnd?: () => void;
  onSelect: (name: string, effort?: string | null) => void;
}) {
  const detail = compactModelName(preset.model);
  const effortOptions = preset.reasoningEffortOptions?.filter(Boolean) ?? [];
  const defaultEffort = preset.defaultReasoningEffort ?? null;
  const effectiveEffort = effortOverride ?? defaultEffort;
  const hasEffortSubmenu = effortOptions.length > 1;
  const displayEffort = effectiveEffort
    ? (effortLabelFor ? effortLabelFor(effectiveEffort) : effortLabel(effectiveEffort))
    : null;

  return (
    <button
      type="button"
      role="option"
      aria-label={preset.name}
      aria-selected={selected}
      aria-haspopup={hasEffortSubmenu ? "menu" : undefined}
      aria-expanded={hasEffortSubmenu ? submenuOpen : undefined}
      onMouseEnter={(event) => onHoverStart?.(event.currentTarget)}
      onMouseLeave={() => onHoverEnd?.()}
      onFocus={(event) => onHoverStart?.(event.currentTarget)}
      onClick={() => onSelect(preset.name)}
      className={cn(
        floatingItemClassName,
        floatingItemFocusClassName,
        "flex min-h-8 w-full cursor-pointer items-center gap-2 rounded-lg px-2 py-1.5 text-left transition-colors",
        selected || submenuOpen
          ? "bg-muted/55 text-foreground"
          : "hover:bg-muted/45",
      )}
    >
      <PresetProviderIcon
        label={preset.name}
        modelDetail={detail}
        provider={preset.provider}
        isHero={false}
      />
      <span className="flex min-w-0 flex-1 flex-col">
        <span className="flex min-w-0 items-baseline gap-1.5">
          <span className="truncate text-[13px] font-medium leading-tight text-foreground">
            {preset.name}
          </span>
          {displayEffort ? (
            <span
              data-testid={`model-picker-effort-hint-${preset.name}`}
              className="shrink-0 text-[12px] font-normal leading-tight text-muted-foreground/70"
            >
              {displayEffort}
            </span>
          ) : null}
        </span>
        {detail && detail !== preset.name ? (
          <span className="truncate text-[11px] leading-tight text-muted-foreground/65">
            {detail}
          </span>
        ) : null}
      </span>
      {selected ? <Check className="h-3.5 w-3.5 shrink-0 text-foreground/80" aria-hidden /> : null}
      {!selected && hasEffortSubmenu ? (
        <ChevronRight className="h-3.5 w-3.5 shrink-0 text-muted-foreground/60" aria-hidden />
      ) : null}
    </button>
  );
}

function PresetPill({
  label,
  modelDetail,
  provider,
  providerLabel,
  effortLabel,
  needsSetup = false,
  needsAttention = false,
  fallbackModelName,
  fallbackFromLabel,
  isHero,
  offset,
  scale,
}: {
  label: string;
  modelDetail?: string | null;
  provider?: string | null;
  providerLabel?: string | null;
  effortLabel?: string | null;
  needsSetup?: boolean;
  needsAttention?: boolean;
  fallbackModelName?: string | null;
  fallbackFromLabel?: string | null;
  isHero: boolean;
  offset?: number;
  scale?: number;
}) {
  const labelRef = useRef<HTMLSpanElement | null>(null);
  const [labelOverflows, setLabelOverflows] = useState(false);
  const inferredProvider = needsSetup
    ? null
    : provider || inferProviderFromModelName(modelDetail || label);
  const title = [...new Set([label, modelDetail, providerLabel, effortLabel].filter(Boolean))]
    .join(" · ");
  const fallbackTitle = fallbackModelName
    ? `${fallbackFromLabel || label} · using ${fallbackModelName}`
    : title;

  useLayoutEffect(() => {
    const node = labelRef.current;
    if (!node) return;
    const update = () => setLabelOverflows(node.scrollWidth > node.clientWidth + 1);
    update();
    const observer = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(update);
    observer?.observe(node);
    return () => observer?.disconnect();
  }, [label]);

  return (
    <span
      data-fallback={fallbackModelName ? "true" : undefined}
      data-needs-setup={needsSetup ? "true" : undefined}
      data-preset-offset={offset}
      title={fallbackTitle || undefined}
      className={cn(
        "composer-model-badge composer-model-pill inline-flex h-full max-w-full min-w-0 shrink-0 items-center rounded-full border border-border/55 bg-card font-medium text-foreground/70",
        "w-fit",
        "transition-[color,background-color,border-color,transform] duration-150 ease-out group-focus-visible:ring-2 group-focus-visible:ring-ring/45",
        isHero ? "gap-1.5 px-2.5 text-[12px]" : "gap-2 px-3 text-[12.5px]",
        needsSetup && "composer-model-pill-setup",
        needsAttention && "composer-model-pill-setup-attention",
        offset !== undefined && "composer-model-pill-dock",
      )}
      style={scale === undefined ? undefined : {
        height: `${isHero ? 32 : 36}px`,
        transform: `scale(${scale.toFixed(4)})`,
        zIndex: Math.round(scale * 100),
      }}
    >
      {!needsSetup ? (
        <PresetProviderIcon
          label={label}
          modelDetail={modelDetail}
          provider={inferredProvider}
          testId={`composer-model-logo${inferredProvider ? `-${inferredProvider}` : ""}`}
          isHero={isHero}
        />
      ) : null}
      <span
        ref={labelRef}
        className={cn(
          "thread-composer-model-label min-w-0 overflow-hidden whitespace-nowrap text-center",
          labelOverflows && "thread-composer-model-label-fade",
        )}
      >
        {needsSetup ? <SetupPromptLabel label={label} /> : label}
      </span>
      {effortLabel && !needsSetup ? (
        <span
          data-testid="composer-model-effort-tag"
          className={cn(
            "shrink-0 rounded-full bg-muted/70 px-1.5 text-[10.5px] font-semibold leading-4 text-muted-foreground",
            isHero && "px-1 text-[10px]",
          )}
        >
          {effortLabel}
        </span>
      ) : null}
    </span>
  );
}

function SetupPromptLabel({ label }: { label: string }) {
  const separator = label.indexOf(" ");
  if (separator < 0) {
    return <span className="text-foreground/80">{label}</span>;
  }

  return (
    <span data-testid="composer-model-setup-label">
      <span className="text-muted-foreground/90 transition-colors duration-150 group-hover:text-muted-foreground motion-reduce:transition-none">
        {label.slice(0, separator)}
      </span>
      {" "}
      <span className="text-foreground/80 transition-colors duration-150 group-hover:text-foreground/90 motion-reduce:transition-none">
        {label.slice(separator + 1)}
      </span>
    </span>
  );
}

export function PresetProviderIcon({
  label,
  modelDetail,
  provider,
  testId,
  isHero,
}: {
  label: string;
  modelDetail?: string | null;
  provider?: string | null;
  testId?: string;
  isHero: boolean;
}) {
  const inferredProvider = provider || inferProviderFromModelName(modelDetail || label);
  const brand = providerBrand(modelBrandKey(modelDetail || label) ?? inferredProvider);
  const { logoUrl, onLogoError, onLogoLoad } = useLogoFallback(brand?.logoUrls);
  return (
    <span
      data-testid={testId}
      className={cn(
        "composer-model-provider-icon grid shrink-0 place-items-center",
        isHero ? "h-4 w-4" : "h-[18px] w-[18px]",
      )}
      aria-hidden
    >
      {logoUrl ? (
        <img
          src={logoUrl}
          alt=""
          draggable={false}
          decoding="async"
          loading="lazy"
          className={cn(
            "object-contain",
            isHero ? "h-3.5 w-3.5" : "h-[18px] w-[18px]",
            brand?.invertInDarkMode && "dark:invert",
          )}
          onLoad={onLogoLoad}
          onError={onLogoError}
        />
      ) : brand ? (
        <span
          className={cn(
            "grid h-full w-full place-items-center rounded-full text-white",
            isHero ? "text-[7.5px]" : "text-[8px]",
          )}
          style={{ backgroundColor: brand.color }}
        >
          {brand.initials.slice(0, 2)}
        </span>
      ) : (
        <Sparkles className="h-3 w-3 text-muted-foreground/65" />
      )}
    </span>
  );
}
