import {
  Component,
  forwardRef,
  type CSSProperties,
  type ReactNode,
  type RefObject,
  type WheelEvent as ReactWheelEvent,
  useCallback,
  useEffect,
  useImperativeHandle,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { ArrowDown } from "lucide-react";
import { useTranslation } from "react-i18next";

import { PromptRail } from "@/components/thread/PromptRail";
import { ThreadComposerChromeHiddenProvider } from "@/components/thread/composerChrome";
import { ThreadMessages } from "@/components/thread/ThreadMessages";
import { isAgentActivityMember } from "@/components/thread/AgentActivityCluster";
import { ThreadCameraController } from "@/components/thread/thread-camera";
import {
  ThreadMotionCoordinator,
  type ThreadMotionGeometry,
} from "@/components/thread/thread-motion";
import { Button } from "@/components/ui/button";
import { releaseFocusWithin, useExitPresence } from "@/hooks/useExitPresence";
import {
  findPromptElement,
  promptTop,
} from "@/components/thread/promptNavigation";
import { cn } from "@/lib/utils";
import type {
  CliAppInfo,
  DelegatedChildReference,
  McpPresetInfo,
  PendingPromptReveal,
  RetryStatus,
  SessionPromptSummary,
  SessionTurnSummary,
  SlashCommand,
  UIMessage,
} from "@/lib/types";
import type { RevealPromptTarget } from "@/hooks/useSessions";

export interface ThreadViewportHandle {
  jumpToUserPrompt: (promptId: string) => void;
  jumpToChild: (childId: string) => void;
  cancelAutoScroll: () => void;
  captureViewState: () => ThreadViewportState;
  restoreViewState: (state: ThreadViewportState | null) => void;
}

export interface ThreadViewportState {
  scrollTop: number;
  anchorKey: string | null;
  anchorOffsetTop: number | null;
}

interface ThreadViewportProps {
  messages: UIMessage[];
  isStreaming: boolean;
  /** Optimistic or canonical start time for the active turn, in unix seconds. */
  runStartedAt?: number | null;
  retryStatus?: RetryStatus | null;
  composer?: ReactNode;
  obscured?: boolean;
  emptyState?: ReactNode;
  scrollToBottomSignal?: number;
  activeTurnId?: string | null;
  activeTurnStartedHere?: boolean;
  conversationKey?: string | null;
  conversationReady?: boolean;
  conversationLoading?: boolean;
  showScrollToBottomButton?: boolean;
  showPromptRail?: boolean;
  cliApps?: CliAppInfo[];
  mcpPresets?: McpPresetInfo[];
  slashCommands?: SlashCommand[];
  forkBoundaryMessageCount?: number | null;
  hasMoreBefore?: boolean;
  loadingOlder?: boolean;
  hasMoreAfter?: boolean;
  loadingNewer?: boolean;
  tailActivityPending?: boolean;
  userMessageOffset?: number;
  onLoadOlder?: () => Promise<void> | void;
  onLoadNewer?: () => Promise<void> | void;
  onGoToLatest?: () => Promise<boolean | void> | void;
  /** Bounded visible user prompt summaries for the left rail, when loaded. */
  sessionPrompts?: SessionPromptSummary[];
  sessionPromptTotal?: number;
  hasMorePromptsBefore?: boolean;
  loadingMorePrompts?: boolean;
  onLoadMorePrompts?: () => void;
  onRevealPrompt?: (target: RevealPromptTarget) => void;
  pendingReveal?: PendingPromptReveal | null;
  onPendingRevealHandled?: (requestId: number) => void;
  onRetryReveal?: () => void;
  onDismissRevealError?: () => void;
  /** Whole-session turn index for the left rail, when loaded. */
  sessionTurns?: SessionTurnSummary[];
  sessionTurnTotal?: number;
  onNeedSessionTurns?: () => void;
  onJumpToTurn?: (cursor: string) => void;
  onOpenFilePreview?: (path: string) => void;
  onRetryMessage?: () => void;
  onForkFromMessage?: (beforeUserIndex: number) => void;
  onOpenChildHistory?: (child: DelegatedChildReference, trigger: HTMLButtonElement) => void;
  delegatedStatusAvailable?: boolean;
  onQuoteSelection?: (text: string) => void;
  /** Override virtualization (defaults to true in real browser layout engines). */
  virtualize?: boolean;
}

function isVirtualizationSupported(): boolean {
  if (typeof window === "undefined" || typeof ResizeObserver === "undefined") return false;
  return !("happyDOM" in window) && !navigator.userAgent.includes("HappyDOM");
}

const NEAR_BOTTOM_PX = 48;
// Prefetch several screens ahead so older pages arrive before the user can
// reach the top; paging stays invisible during continuous scrolling.
const HISTORY_PREFETCH_VIEWPORTS = 2.5;
const HISTORY_PREFETCH_MIN_PX = 800;
const HISTORY_PREFETCH_MAX_PX = 3200;
const DEFAULT_SCROLL_BUTTON_BOTTOM_PX = 192;
const EXTERNAL_COMPOSER_SCROLL_BUTTON_BOTTOM_PX = 16;
const SCROLL_BUTTON_COMPOSER_GAP_PX = 16;
const SOFT_KEYBOARD_MIN_INSET_PX = 80;
const THREAD_COLUMN_CENTER_STYLE: CSSProperties = {
  left: "calc((100% + var(--thread-column-start, 1rem) - var(--thread-column-end, 1rem)) / 2)",
};
const SESSION_HANDOFF_EXIT_DURATION_MS = 80;
const SESSION_HANDOFF_OPACITY = 0.82;
export const INITIAL_HISTORY_WINDOW = 160;
export const HISTORY_WINDOW_INCREMENT = 120;

interface HistoryScrollAnchor {
  key: string;
  element: HTMLElement;
  /** Last observed offset of the anchor relative to the scrollport top (`rect.top - viewport.top`). */
  viewportTop: number;
  /** Top of the anchor in scroll-content coordinates (`scrollTop + (rect.top - viewport.top)`).
   *  Invariant under user scrolling so ResizeObserver / async prepends never snap back
   *  against active momentum scrolling. */
  documentTop: number;
  scrollHeight: number;
}

interface PrependScrollSnapshot {
  anchorElement: HTMLElement | null;
  anchorKey: string | null;
  anchorViewportTop: number;
  scrollHeight: number;
}

interface PrependScrollAnchorBoundaryProps {
  firstMessageId: string | null;
  messageCount: number;
  enabled: boolean;
  scrollRef: RefObject<HTMLDivElement | null>;
  contentRef: RefObject<HTMLDivElement | null>;
  onRestoreScroll: (nextTop: number, anchor: HistoryScrollAnchor | null) => void;
  children: ReactNode;
}

/**
 * Captures the exact visible anchor geometry synchronously immediately before
 * React mutates the DOM for a prepend (`getSnapshotBeforeUpdate`) and restores
 * `scrollTop` synchronously before paint (`componentDidUpdate`), preventing
 * scroll drift or relocation during continuous infinite scrolling.
 */
class PrependScrollAnchorBoundary extends Component<PrependScrollAnchorBoundaryProps> {
  getSnapshotBeforeUpdate(
    prevProps: PrependScrollAnchorBoundaryProps,
  ): PrependScrollSnapshot | null {
    if (
      !this.props.enabled
      || prevProps.firstMessageId === null
      || this.props.firstMessageId === prevProps.firstMessageId
      || this.props.messageCount <= prevProps.messageCount
    ) {
      return null;
    }
    const scroller = this.props.scrollRef.current;
    const content = this.props.contentRef.current;
    if (!scroller || !content) return null;
    const viewport = scroller.getBoundingClientRect();
    const anchorElement = visibleHistoryUnit(content, viewport);
    return {
      anchorElement,
      anchorKey: anchorElement?.dataset.threadDisplayUnit ?? null,
      anchorViewportTop: anchorElement
        ? anchorElement.getBoundingClientRect().top - viewport.top
        : 0,
      scrollHeight: scroller.scrollHeight,
    };
  }

  componentDidUpdate(
    _prevProps: PrependScrollAnchorBoundaryProps,
    _prevState: Readonly<Record<string, never>>,
    snapshot: PrependScrollSnapshot | null,
  ): void {
    if (!snapshot) return;
    const scroller = this.props.scrollRef.current;
    const content = this.props.contentRef.current;
    if (!scroller || !content) return;

    let element: HTMLElement | null =
      snapshot.anchorElement?.isConnected && content.contains(snapshot.anchorElement)
        ? snapshot.anchorElement
        : null;
    if (!element && snapshot.anchorKey) {
      element = Array.from(
        content.querySelectorAll<HTMLElement>(THREAD_DISPLAY_UNIT_SELECTOR),
      ).find((candidate) => candidate.dataset.threadDisplayUnit === snapshot.anchorKey) ?? null;
    }

    const viewport = scroller.getBoundingClientRect();
    let delta: number;
    let nextViewportTop = 0;
    if (element) {
      nextViewportTop = element.getBoundingClientRect().top - viewport.top;
      delta = nextViewportTop - snapshot.anchorViewportTop;
    } else {
      delta = scroller.scrollHeight - snapshot.scrollHeight;
    }

    const maxScrollTop = Math.max(0, scroller.scrollHeight - scroller.clientHeight);
    const nextTop = Math.abs(delta) >= 0.5
      ? Math.min(maxScrollTop, Math.max(0, scroller.scrollTop + delta))
      : scroller.scrollTop;
    const restoredViewportTop = element
      ? nextViewportTop - (nextTop - scroller.scrollTop)
      : 0;
    const nextAnchor: HistoryScrollAnchor | null =
      element && snapshot.anchorKey
        ? {
            key: snapshot.anchorKey,
            element,
            viewportTop: restoredViewportTop,
            documentTop: scroller.scrollTop + nextViewportTop,
            scrollHeight: scroller.scrollHeight,
          }
        : null;
    this.props.onRestoreScroll(nextTop, nextAnchor);
  }

  render() {
    return this.props.children;
  }
}

const THREAD_DISPLAY_UNIT_SELECTOR = "[data-thread-display-unit]";

function historyPrefetchDistance(scroller: HTMLElement): number {
  return Math.min(
    HISTORY_PREFETCH_MAX_PX,
    Math.max(HISTORY_PREFETCH_MIN_PX, scroller.clientHeight * HISTORY_PREFETCH_VIEWPORTS),
  );
}

function visibleHistoryUnit(
  content: HTMLElement,
  viewport: DOMRect,
): HTMLElement | null {
  // Scroll is a hot path. Hit-testing keeps the common case O(1) instead of
  // forcing layout for every mounted message while the trackpad is moving.
  if (typeof document.elementsFromPoint === "function" && viewport.height > 0) {
    const contentBounds = content.getBoundingClientRect();
    const left = Math.max(viewport.left, contentBounds.left);
    const right = Math.min(viewport.right, contentBounds.right);
    const x = left + Math.max(0, right - left) / 2;
    const offsets = [1, 12, 24, Math.min(36, viewport.height / 3), viewport.height / 2];
    for (const offset of offsets) {
      for (const target of document.elementsFromPoint(x, viewport.top + offset)) {
        const unit = target instanceof Element
          ? target.closest<HTMLElement>(THREAD_DISPLAY_UNIT_SELECTOR)
          : null;
        if (unit && content.contains(unit)) return unit;
      }
    }
  }

  // Deterministic fallback for pre-layout states, tests, and older browsers.
  const units = Array.from(
    content.querySelectorAll<HTMLElement>(THREAD_DISPLAY_UNIT_SELECTOR),
  );
  return units.find((unit) => {
    const bounds = unit.getBoundingClientRect();
    return bounds.bottom > viewport.top && bounds.top < viewport.bottom;
  }) ?? units[0] ?? null;
}

export function windowMessages(messages: UIMessage[], visibleCount: number): UIMessage[] {
  if (messages.length <= visibleCount) return messages;
  let start = Math.max(0, messages.length - visibleCount);
  while (
    start > 0
    && (
      (
        isAgentActivityMember(messages[start])
        && isAgentActivityMember(messages[start - 1])
      )
      || (
        Boolean(messages[start].turnId)
        && messages[start].turnId === messages[start - 1].turnId
      )
    )
  ) {
    start -= 1;
  }
  return messages.slice(start);
}

function isKeyboardEditableElement(element: Element | null): element is HTMLElement {
  if (!(element instanceof HTMLElement)) return false;
  if (element.isContentEditable) return true;
  if (element instanceof HTMLTextAreaElement) return true;
  if (!(element instanceof HTMLInputElement)) return false;
  return ![
    "button",
    "checkbox",
    "color",
    "file",
    "hidden",
    "image",
    "radio",
    "range",
    "reset",
    "submit",
  ].includes(element.type);
}

function isThreadDisclosureTarget(target: EventTarget | null): boolean {
  return target instanceof Element
    && target.closest("[data-thread-disclosure]") !== null;
}

function findThreadDisclosureUnit(
  target: EventTarget | null,
  content: HTMLElement | null,
): HTMLElement | null {
  if (!(target instanceof Element) || !content) return null;
  const disclosure = target.closest("[data-thread-disclosure]");
  if (!disclosure) return null;
  const unit = disclosure.closest<HTMLElement>(THREAD_DISPLAY_UNIT_SELECTOR);
  return unit && content.contains(unit) ? unit : null;
}

function isKeyboardControl(element: Element | null): boolean {
  return element instanceof HTMLElement
    && element.closest(
      "button, a[href], select, [role='button'], [role='menuitem'], [role='option']",
    ) !== null;
}

type ThreadScrollDirection = "backward" | "forward";

const KEYBOARD_SCROLL_DIRECTIONS: Readonly<
  Partial<Record<string, ThreadScrollDirection>>
> = {
  ArrowUp: "backward",
  PageUp: "backward",
  Home: "backward",
  ArrowDown: "forward",
  PageDown: "forward",
  End: "forward",
};

function directionFromDelta(deltaY: number): ThreadScrollDirection | null {
  return deltaY < 0 ? "backward" : deltaY > 0 ? "forward" : null;
}

function keyboardScrollDirection(
  event: KeyboardEvent,
): ThreadScrollDirection | null {
  if (event.key === " ") {
    return event.shiftKey ? "backward" : "forward";
  }
  return KEYBOARD_SCROLL_DIRECTIONS[event.key] ?? null;
}

function canScrollInDirection(
  element: HTMLElement,
  direction: ThreadScrollDirection | null,
): boolean {
  switch (direction) {
    case "backward":
      return element.scrollTop > 0;
    case "forward":
      return (
        element.scrollTop
        < Math.max(0, element.scrollHeight - element.clientHeight)
      );
    default:
      return false;
  }
}

function hasScrollableNestedAncestor(
  target: EventTarget | null,
  boundary: HTMLElement,
  direction: ThreadScrollDirection,
): boolean {
  let node = target instanceof Element ? target : null;
  while (node && node !== boundary) {
    if (node instanceof HTMLElement && node.scrollHeight > node.clientHeight + 2) {
      const style = window.getComputedStyle(node);
      const overflowY = style.overflowY;
      if (overflowY === "auto" || overflowY === "scroll" || overflowY === "overlay") {
        if (
          canScrollInDirection(node, direction)
          || style.overscrollBehaviorY === "contain"
          || style.overscrollBehaviorY === "none"
        ) {
          return true;
        }
      }
    }
    node = node.parentElement;
  }
  return false;
}

function isPointerOnScrollbar(element: HTMLElement, event: PointerEvent): boolean {
  if (element.offsetWidth <= element.clientWidth) return false;
  const rect = element.getBoundingClientRect();
  return event.clientX >= rect.left + element.clientWidth || event.clientX < rect.left;
}

function readSoftKeyboardInsetBottom(container: HTMLElement | null): number {
  const viewport = window.visualViewport;
  if (!viewport) return 0;
  const active = document.activeElement;
  if (!isKeyboardEditableElement(active) || !container?.contains(active)) return 0;
  const layoutHeight = window.innerHeight || document.documentElement.clientHeight;
  const inset = layoutHeight - viewport.height - viewport.offsetTop;
  return inset >= SOFT_KEYBOARD_MIN_INSET_PX ? Math.ceil(inset) : 0;
}

export const ThreadViewport = forwardRef<ThreadViewportHandle, ThreadViewportProps>(function ThreadViewport({
  messages,
  isStreaming,
  runStartedAt = null,
  retryStatus = null,
  composer,
  obscured = false,
  emptyState,
  scrollToBottomSignal = 0,
  activeTurnId = null,
  activeTurnStartedHere = false,
  conversationKey = null,
  conversationReady = true,
  conversationLoading = false,
  showScrollToBottomButton = true,
  showPromptRail = true,
  cliApps = [],
  mcpPresets = [],
  slashCommands = [],
  forkBoundaryMessageCount = null,
  hasMoreBefore = false,
  loadingOlder = false,
  hasMoreAfter = false,
  loadingNewer = false,
  tailActivityPending = false,
  userMessageOffset = 0,
  onLoadOlder,
  onLoadNewer,
  onGoToLatest,
  sessionPrompts = [],
  sessionPromptTotal = 0,
  hasMorePromptsBefore = false,
  loadingMorePrompts = false,
  onLoadMorePrompts,
  onRevealPrompt,
  pendingReveal = null,
  onPendingRevealHandled,
  onRetryReveal,
  onDismissRevealError,
  sessionTurns = [],
  sessionTurnTotal = 0,
  onNeedSessionTurns,
  onJumpToTurn,
  onOpenFilePreview,
  onRetryMessage,
  onForkFromMessage,
  onOpenChildHistory,
  delegatedStatusAvailable = true,
  onQuoteSelection,
  virtualize = isVirtualizationSupported(),
}, ref) {
  const { t } = useTranslation();
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const viewportFrameRef = useRef<HTMLDivElement>(null);
  const contentRef = useRef<HTMLDivElement>(null);
  const messageRegionRef = useRef<HTMLDivElement>(null);
  const messageContentRef = useRef<HTMLDivElement>(null);
  const emptyStateRef = useRef<HTMLDivElement>(null);
  const composerDockRef = useRef<HTMLDivElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const lastConversationKeyRef = useRef<string | null>(conversationKey);
  const conversationHandoffPendingRef = useRef(conversationKey !== null);
  const revealLatestHistoryMessage = conversationKey !== null
    && conversationReady
    && !conversationLoading
    && (
      conversationHandoffPendingRef.current
      || lastConversationKeyRef.current !== conversationKey
    );
  const conversationHandoffAnimationRef = useRef<Animation | null>(null);
  const pendingConversationScrollRef = useRef(true);
  const pendingGoToLatestScrollRef = useRef(false);
  const pendingPromptJumpRef = useRef<string | null>(null);
  const restoreScrollAfterPrependRef =
    useRef<{ height: number; top: number } | null>(null);
  const handledPrependCommitRef = useRef(false);
  const historyScrollAnchorRef = useRef<HistoryScrollAnchor | null>(null);
  const virtualScrollToPromptRef = useRef<((promptId: string) => boolean) | null>(null);
  const registerVirtualScrollToPrompt = useCallback(
    (handler: ((promptId: string) => boolean) | null) => {
      virtualScrollToPromptRef.current = handler;
    },
    [],
  );
  const composerInputScrollTopRef = useRef<number | null>(null);
  const composerDockHeightRef = useRef(0);
  const [atBottom, setAtBottom] = useState(true);
  const [composerChromeHidden, setComposerChromeHidden] = useState(false);
  const [highlightedPromptId, setHighlightedPromptId] = useState<string | null>(null);
  const [childJump, setChildJump] = useState<{ childId: string; conversationKey: string | null } | null>(null);
  const childHighlightRef = useRef<{ row: HTMLElement; timer: number } | null>(null);
  const [composerDockHeight, setComposerDockHeight] = useState(0);
  const [keyboardInsetBottom, setKeyboardInsetBottom] = useState(0);
  const [hasVerticalOverflow, setHasVerticalOverflow] = useState(false);
  const [visibleMessageCount, setVisibleMessageCount] =
    useState(INITIAL_HISTORY_WINDOW);
  // One wheel notch reaches the viewport twice: the input handler fires first,
  // then the browser reports the resulting geometry as a scroll event. Both
  // paths would extend the window, moving the transcript twice for one gesture
  // and reading as a flash. Coalesce them within a single frame.
  const earlierLoadFrameRef = useRef<number | null>(null);
  const pendingOlderLoadBaseLengthRef = useRef<number | null>(null);
  const prevMessagesMetaRef = useRef<{
    conversationKey: string | null;
    firstId: string | null;
    length: number;
  }>({
    conversationKey,
    firstId: messages[0]?.id ?? null,
    length: messages.length,
  });
  const currentFirstMessageId = messages[0]?.id ?? null;
  const prevMeta = prevMessagesMetaRef.current;
  const isSameConversation = prevMeta.conversationKey === conversationKey;
  const prependedCount =
    isSameConversation
    && messages.length > prevMeta.length
    && currentFirstMessageId !== prevMeta.firstId
    && prevMeta.length > 0
      ? messages.length - prevMeta.length
      : 0;
  const effectiveVisibleMessageCount = !isSameConversation
    ? INITIAL_HISTORY_WINDOW
    : prependedCount > 0 && visibleMessageCount >= prevMeta.length
      ? Math.max(visibleMessageCount + prependedCount, messages.length)
      : visibleMessageCount;
  useLayoutEffect(() => {
    prevMessagesMetaRef.current = {
      conversationKey,
      firstId: currentFirstMessageId,
      length: messages.length,
    };
    if (effectiveVisibleMessageCount !== visibleMessageCount) {
      setVisibleMessageCount(effectiveVisibleMessageCount);
    }
  }, [
    conversationKey,
    currentFirstMessageId,
    effectiveVisibleMessageCount,
    messages.length,
    visibleMessageCount,
  ]);
  const lastObservedScrollTopRef = useRef(0);
  const threadMotionRef = useRef<ThreadMotionCoordinator | null>(null);
  if (threadMotionRef.current === null) {
    const camera = new ThreadCameraController(() => scrollRef.current, {
      onWrite: (top) => {
        lastObservedScrollTopRef.current = top;
      },
    });
    threadMotionRef.current = new ThreadMotionCoordinator({
      camera,
      measure: (promptId) => {
        const scrollEl = scrollRef.current;
        const composerDock = composerDockRef.current;
        if (!scrollEl) return null;
        const composerHeight = composerDock
          ? composerDock.getBoundingClientRect().height || composerDock.offsetHeight
          : 0;
        const prompt = promptId ? findPromptElement(scrollEl, promptId) : null;
        const scrollHeight = scrollEl.scrollHeight;
        const clientHeight = scrollEl.clientHeight;
        const maxScrollTop = Math.max(0, scrollHeight - clientHeight);
        return {
          scrollTop: scrollEl.scrollTop,
          scrollHeight,
          clientHeight,
          maxScrollTop,
          composerHeight,
          promptTop: prompt
            ? Math.min(
                maxScrollTop,
                Math.max(0, promptTop(scrollEl, prompt) - 16),
              )
            : null,
        };
      },
      onGeometry: (geometry: ThreadMotionGeometry) => {
        if (Math.abs(composerDockHeightRef.current - geometry.composerHeight) >= 1) {
          composerDockHeightRef.current = geometry.composerHeight;
          setComposerDockHeight(geometry.composerHeight);
        }
        const nextOverflow = geometry.scrollHeight > geometry.clientHeight + 1;
        setHasVerticalOverflow((current) =>
          current === nextOverflow ? current : nextOverflow,
        );
      },
      onAutoFollow: () => {
        setAtBottom(true);
        setComposerChromeHidden(false);
      },
    });
  }
  const hasMessages = messages.length > 0;
  const dockedLayout = hasMessages || conversationLoading;
  useLayoutEffect(() => {
    scrollRef.current = hasMessages
      ? messageRegionRef.current
      : viewportFrameRef.current;
  }, [hasMessages]);
  const visibleMessages = useMemo(
    () => (virtualize ? messages : windowMessages(messages, effectiveVisibleMessageCount)),
    [effectiveVisibleMessageCount, messages, virtualize],
  );
  const hiddenMessageCount = messages.length - visibleMessages.length;
  const hiddenUserMessageCount =
    userMessageOffset
    + (hiddenMessageCount > 0
      ? messages.slice(0, hiddenMessageCount).filter(
        (message) => message.role === "user" && message.deliveryStatus !== "failed",
      ).length
      : 0);
  const visibleForkBoundaryMessageCount =
    forkBoundaryMessageCount !== null && forkBoundaryMessageCount > hiddenMessageCount
      ? forkBoundaryMessageCount - hiddenMessageCount
      : null;
  const hasComposer = composer !== null && composer !== undefined;
  const scrollButtonBottom =
    keyboardInsetBottom
    + (composerDockHeight > 0
      ? composerDockHeight + SCROLL_BUTTON_COMPOSER_GAP_PX
      : hasComposer
        ? DEFAULT_SCROLL_BUTTON_BOTTOM_PX
        : EXTERNAL_COMPOSER_SCROLL_BUTTON_BOTTOM_PX);
  const scrollViewportStyle =
    keyboardInsetBottom > 0 ? { bottom: keyboardInsetBottom } : undefined;
  const scrollButtonPresence = useExitPresence(
    showScrollToBottomButton && !obscured && (!atBottom || hasMoreAfter) ? true : null,
    180,
  );
  const scrollButtonRef = useRef<HTMLButtonElement>(null);
  useLayoutEffect(() => {
    if (!scrollButtonPresence.open) releaseFocusWithin(scrollButtonRef.current);
  }, [scrollButtonPresence.open]);

  const captureHistoryScrollAnchor = useCallback((preferredElement?: HTMLElement | null) => {
    if (virtualize) return false;
    const scroller = scrollRef.current;
    const content = messageContentRef.current;
    if (!scroller || !content) {
      historyScrollAnchorRef.current = null;
      return false;
    }
    const viewport = scroller.getBoundingClientRect();
    const candidate =
      preferredElement
      && preferredElement.isConnected
      && content.contains(preferredElement)
        ? preferredElement
        : null;
    const element = candidate ?? visibleHistoryUnit(content, viewport);
    const key = element?.dataset.threadDisplayUnit;
    if (!element || !key) {
      historyScrollAnchorRef.current = null;
      return false;
    }
    const viewportTop = element.getBoundingClientRect().top - viewport.top;
    historyScrollAnchorRef.current = {
      key,
      element,
      viewportTop,
      documentTop: scroller.scrollTop + viewportTop,
      scrollHeight: scroller.scrollHeight,
    };
    return true;
  }, [virtualize]);

  const yieldCameraToUser = useCallback((preferredAnchor?: HTMLElement | null) => {
    threadMotionRef.current?.takeUserControl();
    if (preferredAnchor) {
      captureHistoryScrollAnchor(preferredAnchor);
    }
  }, [captureHistoryScrollAnchor]);

  const ensureHistoryScrollAnchor = useCallback(() => {
    const scroller = scrollRef.current;
    const content = messageContentRef.current;
    const current = historyScrollAnchorRef.current;
    if (
      scroller
      && content
      && current
      && current.element.isConnected
      && content.contains(current.element)
    ) {
      const viewport = scroller.getBoundingClientRect();
      const bounds = current.element.getBoundingClientRect();
      if (bounds.bottom > viewport.top && bounds.top < viewport.bottom) {
        // Keep the existing documentTop intact so any layout shift above the
        // anchor that occurs before ResizeObserver fires is still compensated
        // instead of being absorbed as scroll drift.
        current.viewportTop = bounds.top - viewport.top;
        return true;
      }
    }
    return captureHistoryScrollAnchor();
  }, [captureHistoryScrollAnchor]);

  const reconcileHistoryScrollAnchor = useCallback(() => {
    if (virtualize) return false;
    const scroller = scrollRef.current;
    const content = messageContentRef.current;
    const anchor = historyScrollAnchorRef.current;
    if (!scroller || !content || !anchor) return false;
    let element: HTMLElement | null =
      anchor.element.isConnected && content.contains(anchor.element)
        ? anchor.element
        : null;
    if (!element) {
      element = Array.from(
        content.querySelectorAll<HTMLElement>(THREAD_DISPLAY_UNIT_SELECTOR),
      ).find((candidate) => candidate.dataset.threadDisplayUnit === anchor.key) ?? null;
    }
    if (!element) {
      const heightDelta = scroller.scrollHeight - anchor.scrollHeight;
      historyScrollAnchorRef.current = null;
      if (heightDelta > 0.5) {
        const maxScrollTop = Math.max(0, scroller.scrollHeight - scroller.clientHeight);
        const nextTop = Math.min(maxScrollTop, Math.max(0, scroller.scrollTop + heightDelta));
        threadMotionRef.current?.jumpTo(nextTop);
        return true;
      }
      return false;
    }

    const nextViewportTop =
      element.getBoundingClientRect().top - scroller.getBoundingClientRect().top;
    const nextDocumentTop = scroller.scrollTop + nextViewportTop;
    const delta = nextDocumentTop - anchor.documentTop;
    const prevViewportTop = anchor.viewportTop;
    anchor.element = element;
    anchor.documentTop = nextDocumentTop;
    anchor.viewportTop = nextViewportTop;
    anchor.scrollHeight = scroller.scrollHeight;
    if (Math.abs(delta) < 0.5 || Math.abs(nextViewportTop - prevViewportTop) < 0.5) {
      return true;
    }
    const maxScrollTop = Math.max(0, scroller.scrollHeight - scroller.clientHeight);
    const nextTop = Math.min(maxScrollTop, Math.max(0, scroller.scrollTop + delta));
    threadMotionRef.current?.jumpTo(nextTop);
    anchor.viewportTop =
      element.getBoundingClientRect().top - scroller.getBoundingClientRect().top;
    return true;
  }, [virtualize]);

  const handlePrependScrollRestore = useCallback(
    (nextTop: number, anchor: HistoryScrollAnchor | null) => {
      handledPrependCommitRef.current = true;
      restoreScrollAfterPrependRef.current = null;
      if (anchor) {
        historyScrollAnchorRef.current = anchor;
      }
      const el = scrollRef.current;
      if (el && Math.abs(el.scrollTop - nextTop) >= 0.5) {
        threadMotionRef.current?.jumpTo(nextTop);
      }
    },
    [],
  );

  const scrollToBottomNow = useCallback((smooth = false) => {
    historyScrollAnchorRef.current = null;
    const el = scrollRef.current;
    const marker = bottomRef.current;
    const behavior: ScrollBehavior = smooth ? "smooth" : "auto";
    if (el) {
      const top = Math.max(0, el.scrollHeight - el.clientHeight);
      if (smooth) {
        threadMotionRef.current?.navigateLatestTo(top);
      } else {
        threadMotionRef.current?.jumpTo(top);
      }
    } else if (marker) {
      marker.scrollIntoView({ block: "end", behavior });
    }
    setAtBottom(true);
    setComposerChromeHidden(false);
  }, []);

  const scrollToBottom = useCallback(
    (smooth = false, options?: { force?: boolean }) => {
      const force = options?.force ?? false;
      if (!force && threadMotionRef.current?.isAutoFollowPaused()) return;
      if (!smooth) threadMotionRef.current?.resumeAutoFollow();
      scrollToBottomNow(smooth);
    },
    [scrollToBottomNow],
  );

  const loadEarlierMessages = useCallback(() => {
    const el = scrollRef.current;
    if (el && !virtualize) {
      if (captureHistoryScrollAnchor()) {
        restoreScrollAfterPrependRef.current = null;
      } else {
        restoreScrollAfterPrependRef.current = {
          height: el.scrollHeight,
          top: el.scrollTop,
        };
      }
    }
    threadMotionRef.current?.takeUserControl();
    setAtBottom(false);
    if (hiddenMessageCount > 0) {
      setVisibleMessageCount((count) =>
        Math.min(messages.length, count + HISTORY_WINDOW_INCREMENT),
      );
      return;
    }
    if (hasMoreBefore && onLoadOlder && !loadingOlder) {
      pendingOlderLoadBaseLengthRef.current = messages.length;
      void onLoadOlder();
    }
  }, [
    captureHistoryScrollAnchor,
    hasMoreBefore,
    hiddenMessageCount,
    loadingOlder,
    messages.length,
    onLoadOlder,
    virtualize,
  ]);

  const loadNewerMessages = useCallback(() => {
    if (!hasMoreAfter || !onLoadNewer || loadingNewer) return;
    captureHistoryScrollAnchor();
    threadMotionRef.current?.takeUserControl();
    setAtBottom(false);
    setVisibleMessageCount((count) => count + HISTORY_WINDOW_INCREMENT);
    void onLoadNewer();
  }, [captureHistoryScrollAnchor, hasMoreAfter, loadingNewer, onLoadNewer]);

  const maybeLoadEarlierFromScroll = useCallback(() => {
    const el = scrollRef.current;
    if (!el || !hasMessages || pendingConversationScrollRef.current) return;
    if (!threadMotionRef.current?.isBrowsingHistory()) return;
    if (el.scrollTop > historyPrefetchDistance(el)) return;
    if (hiddenMessageCount <= 0 && (!hasMoreBefore || loadingOlder || !onLoadOlder)) return;
    // An input handler and the scroll event that follows it both land here for
    // the same gesture. Only the first one in a frame extends the window.
    if (earlierLoadFrameRef.current !== null) return;
    earlierLoadFrameRef.current = window.requestAnimationFrame(() => {
      earlierLoadFrameRef.current = null;
    });
    loadEarlierMessages();
  }, [
    hasMessages,
    hasMoreBefore,
    hiddenMessageCount,
    loadEarlierMessages,
    loadingOlder,
    onLoadOlder,
  ]);

  // A page can land while the user is still very close to the top (short page
  // or fast fling). Only chain the next page when still within one viewport of
  // the top — never cascade multiple fetches when the user is still screens away.
  useEffect(() => {
    if (loadingOlder || !hasMoreBefore || !onLoadOlder) return undefined;
    const baseLength = pendingOlderLoadBaseLengthRef.current;
    if (baseLength === null || messages.length <= baseLength) return undefined;
    const frame = window.requestAnimationFrame(() => {
      pendingOlderLoadBaseLengthRef.current = null;
      const el = scrollRef.current;
      if (!el || el.scrollTop > Math.max(400, el.clientHeight)) return;
      maybeLoadEarlierFromScroll();
    });
    return () => window.cancelAnimationFrame(frame);
  }, [
    hasMoreBefore,
    loadingOlder,
    maybeLoadEarlierFromScroll,
    messages.length,
    onLoadOlder,
    virtualize,
  ]);

  const maybeLoadNewerFromScroll = useCallback(() => {
    const el = scrollRef.current;
    if (!el || !hasMessages || !hasMoreAfter || loadingNewer || !onLoadNewer) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    if (distanceFromBottom > historyPrefetchDistance(el)) return;
    loadNewerMessages();
  }, [hasMessages, hasMoreAfter, loadNewerMessages, loadingNewer, onLoadNewer]);

  const navigateToVisiblePrompt = useCallback((promptId: string) => {
    const scrollEl = scrollRef.current;
    const prompt = scrollEl ? findPromptElement(scrollEl, promptId) : null;
    if (!scrollEl || !prompt) return false;
    historyScrollAnchorRef.current = null;
    setAtBottom(false);
    const maxScrollTop = Math.max(0, scrollEl.scrollHeight - scrollEl.clientHeight);
    threadMotionRef.current?.navigateHistoryTo(
      Math.min(
        maxScrollTop,
        Math.max(0, promptTop(scrollEl, prompt) - 16),
      ),
    );
    return true;
  }, []);

  const jumpToUserPrompt = useCallback((promptId: string) => {
    if (navigateToVisiblePrompt(promptId)) return;
    if (virtualScrollToPromptRef.current) {
      threadMotionRef.current?.takeUserControl();
      setAtBottom(false);
      if (virtualScrollToPromptRef.current(promptId)) return;
    }
    const index = messages.findIndex(
      (message) => message.id === promptId || message.promptId === promptId,
    );
    if (index < 0) return;
    threadMotionRef.current?.takeUserControl();
    pendingPromptJumpRef.current = promptId;
    setAtBottom(false);
    setVisibleMessageCount((count) => Math.max(count, messages.length - index));
  }, [messages, navigateToVisiblePrompt]);

  const clearChildHighlight = useCallback(() => {
    const highlight = childHighlightRef.current;
    if (!highlight) return;
    delete highlight.row.dataset.jumpHighlighted;
    window.clearTimeout(highlight.timer);
    childHighlightRef.current = null;
  }, []);
  useLayoutEffect(() => clearChildHighlight, [clearChildHighlight, conversationKey]);

  const jumpToChild = useCallback((childId: string) => {
    const index = messages.findIndex((message) => message.delegatedChild?.child_id === childId);
    if (index < 0) return;
    threadMotionRef.current?.takeUserControl();
    pendingConversationScrollRef.current = false;
    pendingGoToLatestScrollRef.current = false;
    pendingPromptJumpRef.current = null;
    historyScrollAnchorRef.current = null;
    setAtBottom(false);
    setChildJump({ childId, conversationKey });
    if (!virtualize) setVisibleMessageCount((count) => Math.max(count, messages.length - index));
  }, [conversationKey, messages, virtualize]);

  const onChildJumpTarget = useCallback((row: HTMLElement) => {
    const scroller = scrollRef.current;
    if (!scroller?.contains(row)) return;
    const activity = row.closest<HTMLElement>("[data-thread-activity-scroll]");
    if (activity) {
      activity.scrollTop = Math.max(0, promptTop(activity, row) - (activity.clientHeight - row.offsetHeight) / 2);
    }
    const scrollRect = scroller.getBoundingClientRect();
    const rowRect = row.getBoundingClientRect();
    const hasRowGeometry = scrollRect.top !== 0 || rowRect.top !== 0
      || scrollRect.height !== 0 || rowRect.height !== 0
      || row.offsetTop > 0;
    if (hasRowGeometry) {
      const top = promptTop(scroller, row) - (scroller.clientHeight - row.offsetHeight) / 2;
      threadMotionRef.current?.navigateHistoryTo(
        Math.max(0, Math.min(top, scroller.scrollHeight - scroller.clientHeight)),
      );
    }
    clearChildHighlight();
    row.dataset.jumpHighlighted = "true";
    childHighlightRef.current = { row, timer: window.setTimeout(clearChildHighlight, 2000) };
    row.focus({ preventScroll: true });
    setChildJump(null);
  }, [clearChildHighlight]);

  const cancelAutoScroll = useCallback(() => {
    threadMotionRef.current?.takeUserControl();
  }, []);

  const captureViewState = useCallback((): ThreadViewportState => {
    const scroller = scrollRef.current;
    const content = messageContentRef.current;
    if (!scroller || !content) {
      return { scrollTop: 0, anchorKey: null, anchorOffsetTop: null };
    }
    const bounds = scroller.getBoundingClientRect();
    const anchor = visibleHistoryUnit(content, bounds);
    const anchorKey = anchor?.dataset.threadDisplayUnit ?? null;
    return {
      scrollTop: scroller.scrollTop,
      anchorKey,
      anchorOffsetTop: anchor
        ? anchor.getBoundingClientRect().top - bounds.top
        : null,
    };
  }, []);

  const restoreViewState = useCallback((state: ThreadViewportState | null) => {
    const scroller = scrollRef.current;
    if (!scroller || !state) return;
    const content = messageContentRef.current;
    const anchor = state.anchorKey && content
      ? Array.from(content.querySelectorAll<HTMLElement>(THREAD_DISPLAY_UNIT_SELECTOR))
          .find((unit) => unit.dataset.threadDisplayUnit === state.anchorKey)
      : null;
    let nextTop = state.scrollTop;
    if (anchor && state.anchorOffsetTop !== null) {
      const bounds = scroller.getBoundingClientRect();
      nextTop += anchor.getBoundingClientRect().top - bounds.top - state.anchorOffsetTop;
    }
    nextTop = Math.min(
      Math.max(0, scroller.scrollHeight - scroller.clientHeight),
      Math.max(0, nextTop),
    );
    threadMotionRef.current?.jumpTo(nextTop);
    historyScrollAnchorRef.current = null;
  }, []);

  useImperativeHandle(
    ref,
    () => ({
      jumpToUserPrompt,
      jumpToChild,
      cancelAutoScroll,
      captureViewState,
      restoreViewState,
    }),
    [cancelAutoScroll, captureViewState, jumpToChild, jumpToUserPrompt, restoreViewState],
  );

  useLayoutEffect(() => {
    const updateKeyboardInset = () => {
      const next = readSoftKeyboardInsetBottom(composerDockRef.current);
      setKeyboardInsetBottom((current) =>
        Math.abs(current - next) < 1 ? current : next,
      );
    };
    updateKeyboardInset();
    const viewport = window.visualViewport;
    viewport?.addEventListener("resize", updateKeyboardInset);
    viewport?.addEventListener("scroll", updateKeyboardInset);
    window.addEventListener("resize", updateKeyboardInset);
    document.addEventListener("focusin", updateKeyboardInset);
    document.addEventListener("focusout", updateKeyboardInset);
    return () => {
      viewport?.removeEventListener("resize", updateKeyboardInset);
      viewport?.removeEventListener("scroll", updateKeyboardInset);
      window.removeEventListener("resize", updateKeyboardInset);
      document.removeEventListener("focusin", updateKeyboardInset);
      document.removeEventListener("focusout", updateKeyboardInset);
    };
  }, []);

  useEffect(() => {
    if (scrollToBottomSignal <= 0) return;
    scrollToBottom(false, { force: true });
  }, [scrollToBottomSignal, scrollToBottom]);

  useLayoutEffect(() => {
    if (lastConversationKeyRef.current === conversationKey) return;
    lastConversationKeyRef.current = conversationKey;
    conversationHandoffAnimationRef.current?.cancel();
    conversationHandoffAnimationRef.current = null;
    conversationHandoffPendingRef.current = conversationKey !== null;
    pendingConversationScrollRef.current = true;
    pendingGoToLatestScrollRef.current = false;
    historyScrollAnchorRef.current = null;
    restoreScrollAfterPrependRef.current = null;
    pendingOlderLoadBaseLengthRef.current = null;
    if (earlierLoadFrameRef.current !== null) {
      window.cancelAnimationFrame(earlierLoadFrameRef.current);
      earlierLoadFrameRef.current = null;
    }
    threadMotionRef.current?.reset();
    setAtBottom(true);
    setComposerChromeHidden(false);
    setHighlightedPromptId(null);
    setChildJump(null);
    setVisibleMessageCount(INITIAL_HISTORY_WINDOW);

    const surface = messageRegionRef.current;
    const reduceMotion = typeof window.matchMedia === "function"
      && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (!surface || reduceMotion || typeof surface.animate !== "function") return;
    conversationHandoffAnimationRef.current = surface.animate(
      [{ opacity: 1 }, { opacity: SESSION_HANDOFF_OPACITY }],
      {
        duration: SESSION_HANDOFF_EXIT_DURATION_MS,
        easing: "cubic-bezier(0.2, 0, 0, 1)",
        fill: "forwards",
      },
    );
  }, [conversationKey, hasMessages]);

  useLayoutEffect(() => {
    if (!conversationReady) {
      threadMotionRef.current?.reset();
      return;
    }
    if (!activeTurnId) {
      threadMotionRef.current?.completeTurn();
      return;
    }

    const promptIndex = messages.findIndex(
      (message) => message.role === "user" && message.turnId === activeTurnId,
    );
    const isNewSubmittedTurn =
      activeTurnStartedHere
      && promptIndex >= 0
      && threadMotionRef.current?.snapshot().turnId !== activeTurnId;
    if (isNewSubmittedTurn) {
      // A turn submitted in this mounted viewport establishes a new prompt
      // origin. A restored turn must first complete open-at-bottom instead.
      pendingConversationScrollRef.current = false;
      historyScrollAnchorRef.current = null;
      setAtBottom(true);
      setComposerChromeHidden(false);
    }
    const prompt = promptIndex >= 0 ? messages[promptIndex] : null;
    if (isNewSubmittedTurn && virtualize && prompt) {
      const scrollEl = scrollRef.current;
      if (scrollEl && !findPromptElement(scrollEl, prompt.id)) {
        // When the user submits while scrolled far up in a virtualized chat,
        // the newly appended prompt sits past the overscan window. Jump to the
        // tail immediately so TanStack Virtual mounts it for anchoring.
        const maxScrollTop = Math.max(0, scrollEl.scrollHeight - scrollEl.clientHeight);
        threadMotionRef.current?.jumpTo(maxScrollTop);
      }
    }
    const hasOutput = promptIndex >= 0
      ? messages
          .slice(promptIndex + 1)
          .some(
            (message) =>
              message.role !== "user"
              && (!message.turnId || message.turnId === activeTurnId),
          )
      : !activeTurnStartedHere && messages.some(
          (message) =>
            message.role !== "user" && message.turnId === activeTurnId,
        );
    threadMotionRef.current?.updateTurn({
      id: activeTurnId,
      promptId: prompt?.id ?? null,
      hasOutput,
      entry: activeTurnStartedHere ? "submitted" : "restored",
    });
  }, [activeTurnId, activeTurnStartedHere, conversationReady, messages, virtualize]);

  const visibleFirstMessageId = visibleMessages[0]?.id ?? null;
  useLayoutEffect(() => {
    if (virtualize || handledPrependCommitRef.current) {
      handledPrependCommitRef.current = false;
      restoreScrollAfterPrependRef.current = null;
      return;
    }
    const pending = restoreScrollAfterPrependRef.current;
    const el = scrollRef.current;
    restoreScrollAfterPrependRef.current = null;
    if (!el) return;
    if (reconcileHistoryScrollAnchor()) return;
    if (!pending) return;
    const delta = el.scrollHeight - pending.height;
    if (Math.abs(delta) < 0.5) return;
    const nextTop = Math.min(
      Math.max(0, el.scrollHeight - el.clientHeight),
      Math.max(0, el.scrollTop + delta),
    );
    threadMotionRef.current?.jumpTo(nextTop);
  }, [
    reconcileHistoryScrollAnchor,
    virtualize,
    visibleFirstMessageId,
    visibleMessages.length,
    messages.length,
  ]);

  useEffect(() => {
    if (!highlightedPromptId) return undefined;
    const timer = window.setTimeout(() => {
      setHighlightedPromptId((current) => (current === highlightedPromptId ? null : current));
    }, 2000);
    return () => window.clearTimeout(timer);
  }, [highlightedPromptId]);

  useLayoutEffect(() => {
    if (!pendingReveal || pendingReveal.status !== "ready" || !pendingReveal.promptId) return;
    pendingConversationScrollRef.current = false;
    pendingGoToLatestScrollRef.current = false;
    const targetId = pendingReveal.promptId;
    const scrollEl = scrollRef.current;
    const mounted = scrollEl ? findPromptElement(scrollEl, targetId) : null;
    if (!mounted) {
      if (virtualScrollToPromptRef.current?.(targetId)) {
        threadMotionRef.current?.takeUserControl();
        setAtBottom(false);
        setHighlightedPromptId(targetId);
        onPendingRevealHandled?.(pendingReveal.requestId);
        return;
      }
      const index = messages.findIndex(
        (message) =>
          message.role === "user"
          && (message.promptId === targetId || message.id === targetId),
      );
      if (index >= 0 && messages.length - index > visibleMessageCount) {
        setVisibleMessageCount((count) => Math.max(count, messages.length - index));
      }
      return;
    }
    navigateToVisiblePrompt(targetId);
    setHighlightedPromptId(targetId);
    onPendingRevealHandled?.(pendingReveal.requestId);
  }, [
    messages,
    navigateToVisiblePrompt,
    onPendingRevealHandled,
    pendingReveal,
    visibleMessageCount,
  ]);

  useLayoutEffect(() => {
    if (!pendingGoToLatestScrollRef.current) return;
    if (hasMoreAfter || !conversationReady) return;
    pendingGoToLatestScrollRef.current = false;
    scrollToBottom(true, { force: true });
  }, [conversationReady, hasMoreAfter, messages.length, scrollToBottom]);

  useLayoutEffect(() => {
    const promptId = pendingPromptJumpRef.current;
    const scrollEl = scrollRef.current;
    if (!promptId || !scrollEl || !findPromptElement(scrollEl, promptId)) return;
    pendingPromptJumpRef.current = null;
    const frame = window.requestAnimationFrame(() => navigateToVisiblePrompt(promptId));
    return () => window.cancelAnimationFrame(frame);
  }, [navigateToVisiblePrompt, visibleMessages.length]);

  useLayoutEffect(() => {
    if (!pendingConversationScrollRef.current) return;
    if (!conversationReady) return;
    if (
      hasMoreAfter
      || pendingReveal?.status === "loading"
      || pendingReveal?.status === "ready"
    ) {
      pendingConversationScrollRef.current = false;
      return;
    }
    if (!conversationKey) {
      pendingConversationScrollRef.current = false;
      scrollToBottom(false, { force: true });
      return;
    }
    scrollToBottom(false, { force: true });
    if (!hasMessages) return;
    pendingConversationScrollRef.current = false;
  }, [
    conversationKey,
    conversationReady,
    hasMessages,
    hasMoreAfter,
    messages,
    pendingReveal?.status,
    scrollToBottom,
  ]);

  useLayoutEffect(() => {
    if (!conversationReady || conversationLoading || !conversationHandoffPendingRef.current) return;
    conversationHandoffPendingRef.current = false;
    conversationHandoffAnimationRef.current?.cancel();
    conversationHandoffAnimationRef.current = null;
  }, [conversationKey, conversationLoading, conversationReady, hasMessages]);

  useLayoutEffect(() => {
    threadMotionRef.current?.invalidateGeometry();
  }, [hasComposer, hasMessages, visibleMessages.length]);

  useEffect(() => () => {
    if (earlierLoadFrameRef.current !== null) {
      window.cancelAnimationFrame(earlierLoadFrameRef.current);
      earlierLoadFrameRef.current = null;
    }
    conversationHandoffAnimationRef.current?.cancel();
    threadMotionRef.current?.dispose();
  }, []);

  useLayoutEffect(() => {
    const el = scrollRef.current;
    const content = contentRef.current;
    const messageRegion = messageRegionRef.current;
    const messageContent = messageContentRef.current;
    const composerDock = composerDockRef.current;
    if (!el) return;

    const invalidateGeometry = () => {
      threadMotionRef.current?.invalidateGeometry();
    };
    const reconcileObservedGeometry = () => {
      if (virtualize && threadMotionRef.current?.isBrowsingHistory()) {
        // Virtualized item measurements resize messageContent continuously
        // during scroll. Avoid synchronous forced layout reads on every item
        // resize while the user is actively browsing history.
        threadMotionRef.current.invalidateGeometry();
        return;
      }
      reconcileHistoryScrollAnchor();
      threadMotionRef.current?.reconcileObservedGeometry();
    };
    reconcileObservedGeometry();
    const observer = typeof ResizeObserver === "undefined"
      ? null
      : new ResizeObserver(reconcileObservedGeometry);
    observer?.observe(el);
    if (content) observer?.observe(content);
    if (messageRegion) observer?.observe(messageRegion);
    if (messageContent) observer?.observe(messageContent);
    if (composerDock) observer?.observe(composerDock);
    window.addEventListener("resize", invalidateGeometry);
    return () => {
      observer?.disconnect();
      window.removeEventListener("resize", invalidateGeometry);
    };
  }, [hasMessages, reconcileHistoryScrollAnchor, virtualize]);

  const scrollHandlersRef = useRef({
    hasMoreAfter,
    ensureHistoryScrollAnchor,
    maybeLoadEarlierFromScroll,
    maybeLoadNewerFromScroll,
    yieldCameraToUser,
  });
  scrollHandlersRef.current = {
    hasMoreAfter,
    ensureHistoryScrollAnchor,
    maybeLoadEarlierFromScroll,
    maybeLoadNewerFromScroll,
    yieldCameraToUser,
  };

  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;

    const onScroll = (allowHistoryLoad = true) => {
      const {
        hasMoreAfter: moreAfter,
        ensureHistoryScrollAnchor: ensureAnchor,
        maybeLoadEarlierFromScroll: loadEarlier,
        maybeLoadNewerFromScroll: loadNewer,
      } = scrollHandlersRef.current;
      const distance = el.scrollHeight - el.scrollTop - el.clientHeight;
      const near = distance < NEAR_BOTTOM_PX;
      const owner = threadMotionRef.current?.observeScroll(near && !moreAfter) ?? "automatic";
      const logicallyAtBottom = !moreAfter && (owner === "automatic" || (owner === "navigation" && near));
      setAtBottom((current) =>
        current === logicallyAtBottom ? current : logicallyAtBottom,
      );
      if (owner === "user" || moreAfter) {
        ensureAnchor();
        if (allowHistoryLoad) {
          loadEarlier();
          loadNewer();
        }
      } else if (near) {
        historyScrollAnchorRef.current = null;
      }
    };

    lastObservedScrollTopRef.current = el.scrollTop;
    onScroll(false);
    let pointerDownOnScroller = false;
    let touchActive = false;
    let touchScrollGraceTimer: number | null = null;
    const clearTouchGrace = () => {
      if (touchScrollGraceTimer !== null) {
        window.clearTimeout(touchScrollGraceTimer);
        touchScrollGraceTimer = null;
      }
    };
    const armTouchScrollGrace = () => {
      clearTouchGrace();
      // Keep watching native scroll events briefly after touchend or
      // touchcancel (Android/Chromium fires touchcancel as soon as the
      // compositor claims a native vertical scroll gesture, stopping touchmove).
      touchScrollGraceTimer = window.setTimeout(() => {
        touchScrollGraceTimer = null;
        touchActive = false;
      }, 800);
    };
    const handleScroll = () => {
      const currentTop = el.scrollTop;
      const prevTop = lastObservedScrollTopRef.current;
      const maxScrollTop = Math.max(0, el.scrollHeight - el.clientHeight);
      lastObservedScrollTopRef.current = currentTop;
      if (pointerDownOnScroller) {
        pointerDownOnScroller = false;
        scrollHandlersRef.current.yieldCameraToUser();
      } else if (
        touchActive
        && currentTop < prevTop - 1
        && currentTop < maxScrollTop - 1
      ) {
        setComposerChromeHidden(true);
        scrollHandlersRef.current.yieldCameraToUser();
      }
      if (touchScrollGraceTimer !== null) {
        armTouchScrollGrace();
      }
      onScroll(true);
    };
    const handleDirectionalInput = (
      direction: ThreadScrollDirection | null,
      target?: EventTarget | null,
    ) => {
      if (!direction) return;
      if (target && hasScrollableNestedAncestor(target, el, direction)) return;
      const canScroll = canScrollInDirection(el, direction);
      const towardLatest = direction === "forward";
      // Respond to the user's direction, not scroll events emitted when the
      // composer changes height or the transcript restores its anchor.
      if (canScroll || towardLatest) setComposerChromeHidden(!towardLatest);
      threadMotionRef.current?.handleUserScrollIntent(canScroll, towardLatest);
      if (!towardLatest && !canScroll) {
        threadMotionRef.current?.takeUserControl();
        scrollHandlersRef.current.maybeLoadEarlierFromScroll();
      }
    };
    const handleWheel = (event: WheelEvent) => {
      clearTouchGrace();
      touchActive = false;
      if (
        event.defaultPrevented
        || event.ctrlKey
        || Math.abs(event.deltaY) <= Math.abs(event.deltaX)
      ) {
        return;
      }
      handleDirectionalInput(directionFromDelta(event.deltaY), event.target);
    };
    const handlePointerDown = (event: PointerEvent) => {
      if (event.button !== 0) return;
      if (event.target === el) {
        if (isPointerOnScrollbar(el, event)) {
          scrollHandlersRef.current.yieldCameraToUser();
          return;
        }
        // Clicking empty side margins of the full-width scroller must not pause
        // streaming auto-follow unless a scroll actually occurs while pressed.
        pointerDownOnScroller = true;
        return;
      }
      if (isThreadDisclosureTarget(event.target)) {
        scrollHandlersRef.current.yieldCameraToUser(
          findThreadDisclosureUnit(event.target, messageContentRef.current),
        );
      }
    };
    const handlePointerEnd = () => {
      pointerDownOnScroller = false;
    };
    let lastTouchX: number | null = null;
    let lastTouchY: number | null = null;
    const handleTouchStart = (event: TouchEvent) => {
      if (event.touches.length !== 1) {
        lastTouchX = null;
        lastTouchY = null;
        return;
      }
      clearTouchGrace();
      touchActive = true;
      lastObservedScrollTopRef.current = el.scrollTop;
      const touch = event.touches[0];
      lastTouchX = typeof touch?.clientX === "number" ? touch.clientX : null;
      lastTouchY = typeof touch?.clientY === "number" ? touch.clientY : null;
    };
    const handleTouchMove = (event: TouchEvent) => {
      if (event.touches.length !== 1) {
        lastTouchX = null;
        lastTouchY = null;
        return;
      }
      const touch = event.touches[0];
      const currentX = typeof touch?.clientX === "number" ? touch.clientX : null;
      const currentY = typeof touch?.clientY === "number" ? touch.clientY : null;
      const scrollDeltaX =
        lastTouchX !== null && currentX !== null
          ? lastTouchX - currentX
          : 0;
      const scrollDeltaY =
        lastTouchY !== null && currentY !== null
          ? lastTouchY - currentY
          : 0;
      lastTouchX = currentX;
      lastTouchY = currentY;
      if (Math.abs(scrollDeltaY) <= Math.abs(scrollDeltaX)) return;
      handleDirectionalInput(directionFromDelta(scrollDeltaY), event.target);
    };
    const handleTouchEnd = () => {
      lastTouchX = null;
      lastTouchY = null;
      if (touchActive) armTouchScrollGrace();
    };
    const handleKeyDown = (event: KeyboardEvent) => {
      if (
        event.defaultPrevented
        || event.altKey
        || event.ctrlKey
        || event.metaKey
        || isKeyboardEditableElement(event.target as Element | null)
      ) {
        return;
      }
      if (
        (event.key === "Enter" || event.key === " ")
        && isThreadDisclosureTarget(event.target)
      ) {
        scrollHandlersRef.current.yieldCameraToUser(
          findThreadDisclosureUnit(event.target, messageContentRef.current),
        );
        return;
      }
      if (isKeyboardControl(event.target as Element | null)) return;
      handleDirectionalInput(keyboardScrollDirection(event), event.target);
    };
    el.addEventListener("scroll", handleScroll, { passive: true });
    el.addEventListener("wheel", handleWheel, { passive: true });
    el.addEventListener("touchstart", handleTouchStart, { passive: true });
    el.addEventListener("touchmove", handleTouchMove, { passive: true });
    el.addEventListener("touchend", handleTouchEnd, { passive: true });
    el.addEventListener("touchcancel", handleTouchEnd, { passive: true });
    el.addEventListener("pointerdown", handlePointerDown);
    window.addEventListener("pointerup", handlePointerEnd);
    window.addEventListener("pointercancel", handlePointerEnd);
    el.addEventListener("keydown", handleKeyDown);
    return () => {
      clearTouchGrace();
      el.removeEventListener("scroll", handleScroll);
      el.removeEventListener("wheel", handleWheel);
      el.removeEventListener("touchstart", handleTouchStart);
      el.removeEventListener("touchmove", handleTouchMove);
      el.removeEventListener("touchend", handleTouchEnd);
      el.removeEventListener("touchcancel", handleTouchEnd);
      el.removeEventListener("pointerdown", handlePointerDown);
      window.removeEventListener("pointerup", handlePointerEnd);
      window.removeEventListener("pointercancel", handlePointerEnd);
      el.removeEventListener("keydown", handleKeyDown);
    };
  }, [hasMessages]);

  const forwardSideWheelToMessages = useCallback((event: ReactWheelEvent<HTMLDivElement>) => {
    if (
      !hasMessages
      || obscured
      || event.defaultPrevented
      || event.ctrlKey
      || Math.abs(event.deltaY) <= Math.abs(event.deltaX)
    ) {
      return;
    }
    const target = event.target;
    if (!(target instanceof Node) || !event.currentTarget.contains(target)) {
      return;
    }
    const targetElement = target instanceof Element ? target : target.parentElement;
    if (targetElement?.closest("[data-testid='thread-composer-motion']")) {
      return;
    }
    const scrollEl = messageRegionRef.current;
    if (!scrollEl) return;
    const deltaPx = event.deltaMode === 1
      ? event.deltaY * 16
      : event.deltaMode === 2
        ? event.deltaY * Math.max(1, scrollEl.clientHeight)
        : event.deltaY;
    if (!deltaPx) return;
    const direction = directionFromDelta(deltaPx);
    if (direction) {
      const canScroll = canScrollInDirection(scrollEl, direction);
      const towardLatest = direction === "forward";
      if (canScroll || towardLatest) setComposerChromeHidden(!towardLatest);
      threadMotionRef.current?.handleUserScrollIntent(canScroll, towardLatest);
      if (!towardLatest && !canScroll) {
        threadMotionRef.current?.takeUserControl();
        scrollHandlersRef.current.maybeLoadEarlierFromScroll();
      }
    }
    scrollEl.scrollTop += deltaPx;
  }, [hasMessages, obscured]);

  return (
    <div
      className="thread-viewport relative flex min-h-0 flex-1 overflow-hidden"
      aria-hidden={obscured || undefined}
      {...(obscured ? { inert: "" } : {})}
      style={obscured ? { visibility: "hidden" } : undefined}
    >
      <div
        ref={viewportFrameRef}
        className={cn(
          "thread-viewport-frame absolute inset-0",
          hasMessages
            ? "overflow-hidden"
            : cn(
                "thread-viewport-scrollbar scroll-auto",
                "[overflow-anchor:none] [scrollbar-width:none]",
                "[&::-webkit-scrollbar]:hidden",
                hasVerticalOverflow ? "overflow-y-auto overscroll-y-contain" : "overflow-hidden",
              ),
        )}
        style={scrollViewportStyle}
      >
        <div
          ref={contentRef}
          data-testid={!dockedLayout ? "thread-welcome-layout" : undefined}
          data-layout={hasComposer ? (dockedLayout ? "thread" : "hero") : "external"}
          className={cn(
            "thread-layout mx-auto grid min-h-full w-full grid-cols-1",
            dockedLayout
              ? "h-full"
              : "max-w-[72rem] px-3 pb-[calc(0.75rem+env(safe-area-inset-bottom))] pt-6 sm:px-4 sm:py-12",
          )}
        >
          {hasMessages ? (
            <>
              <div
                ref={messageRegionRef}
                data-testid="thread-message-region"
                className={cn(
                  "thread-message-viewport thread-viewport-scrollbar relative col-start-1 row-start-1 flex min-h-0 min-w-0 flex-col",
                  "scroll-auto justify-start overflow-x-hidden overscroll-y-contain px-3 pb-0 pt-3",
                  // The thread shell narrows these insets to make room for its right rail.
                  "thread-column-insets sm:pl-[var(--thread-column-start,1rem)] sm:pr-[var(--thread-column-end,1rem)]",
                  !virtualize && (!atBottom || hasMoreAfter)
                    ? "[overflow-anchor:auto]"
                    : "[overflow-anchor:none]",
                  "[scrollbar-width:none] [&::-webkit-scrollbar]:hidden",
                  obscured ? "overflow-hidden" : "overflow-y-auto",
                )}
              >
                <div
                  ref={messageContentRef}
                  className="mx-auto w-full max-w-[46rem]"
                >
                  <PrependScrollAnchorBoundary
                    firstMessageId={visibleFirstMessageId}
                    messageCount={visibleMessages.length}
                    enabled={
                      !virtualize
                      && !pendingConversationScrollRef.current
                      && (!atBottom || hasMoreAfter || Boolean(threadMotionRef.current?.isBrowsingHistory()))
                    }
                    scrollRef={scrollRef}
                    contentRef={messageContentRef}
                    onRestoreScroll={handlePrependScrollRestore}
                  >
                    <ThreadMessages
                      messages={visibleMessages}
                      isStreaming={isStreaming}
                      revealLatestHistoryMessage={revealLatestHistoryMessage}
                      activeTurnId={activeTurnId}
                      runStartedAt={runStartedAt}
                      retryStatus={retryStatus}
                      hiddenUserMessageCount={hiddenUserMessageCount}
                      cliApps={cliApps}
                      mcpPresets={mcpPresets}
                      slashCommands={slashCommands}
                      forkBoundaryMessageCount={visibleForkBoundaryMessageCount}
                      onOpenFilePreview={onOpenFilePreview}
                      onRetryMessage={onRetryMessage}
                      onForkFromMessage={onForkFromMessage}
                      onOpenChildHistory={onOpenChildHistory}
                      delegatedStatusAvailable={delegatedStatusAvailable}
                      onQuoteSelection={onQuoteSelection}
                      highlightedPromptId={highlightedPromptId}
                      childJump={childJump?.conversationKey === conversationKey ? childJump : null}
                      onChildJumpTarget={onChildJumpTarget}
                      scrollRef={messageRegionRef}
                      virtualize={virtualize}
                      onRegisterScrollToPrompt={registerVirtualScrollToPrompt}
                    />
                  </PrependScrollAnchorBoundary>
                </div>
                <div aria-hidden className="thread-message-end-gap shrink-0 [overflow-anchor:none]" />
                <div ref={bottomRef} aria-hidden className="h-px shrink-0 [overflow-anchor:none]" />
              </div>
              <div
                aria-hidden
                className="thread-message-bottom-fade pointer-events-none col-start-1 row-start-1 z-10 w-full self-end"
              />
            </>
          ) : (
            <div
              ref={emptyStateRef}
              data-testid="thread-empty-region"
              className={cn(
                "row-start-1 flex min-h-0 min-w-0 w-full items-center justify-center",
                hasComposer && !dockedLayout && "sm:items-end sm:pb-8",
              )}
            >
              {emptyState}
            </div>
          )}

          {hasComposer ? (
            <div
              ref={composerDockRef}
              data-testid="thread-composer-dock"
              onWheel={forwardSideWheelToMessages}
              onInputCapture={(event) => {
                if (event.target instanceof HTMLTextAreaElement) {
                  composerInputScrollTopRef.current = scrollRef.current?.scrollTop ?? null;
                  threadMotionRef.current?.handleComposerInput();
                }
              }}
              onInput={(event) => {
                if (!(event.target instanceof HTMLTextAreaElement)) return;
                const previousScrollTop = composerInputScrollTopRef.current;
                composerInputScrollTopRef.current = null;
                const scrollEl = scrollRef.current;
                if (scrollEl && previousScrollTop !== null) {
                  // Textarea autosizing briefly collapses to `height: auto` while
                  // measuring. Chrome can clamp the sibling thread scrollport in
                  // that intermediate layout; restore it before paint, then let
                  // ResizeObserver handle any real final composer height change.
                  scrollEl.scrollTop = previousScrollTop;
                }
              }}
              className={cn(
                "row-start-2 z-10 min-w-0 w-full",
                dockedLayout ? "thread-composer-dock relative" : "relative self-center",
              )}
            >
              <div
                className={cn(
                  "min-w-0",
                  dockedLayout
                    ? "thread-column-insets px-3 pb-[calc(0.75rem+env(safe-area-inset-bottom))] sm:pl-[var(--thread-column-start,1rem)] sm:pr-[var(--thread-column-end,1rem)]"
                    : "",
                )}
              >
                <div
                  data-testid="thread-composer-motion"
                  className="mx-auto min-w-0 w-full max-w-[58rem]"
                >
                  <ThreadComposerChromeHiddenProvider value={hasMessages && composerChromeHidden}>
                    {composer}
                  </ThreadComposerChromeHiddenProvider>
                </div>
              </div>
            </div>
          ) : null}

          {hasComposer ? (
            <div
              aria-hidden
              className="thread-layout-spacer row-start-3 min-h-0 overflow-hidden"
            />
          ) : null}
        </div>
        {!hasMessages ? <div ref={bottomRef} aria-hidden className="h-px" /> : null}
      </div>

      <div
        aria-hidden
        className="pointer-events-none absolute inset-x-0 top-0 h-3 bg-gradient-to-b from-background to-transparent"
      />

      {hasMessages && !obscured && pendingReveal?.status === "error" ? (
        <div
          role="status"
          data-testid="prompt-reveal-error"
          className="thread-column-position absolute top-4 z-30 flex max-w-[min(92vw,32rem)] -translate-x-1/2 flex-wrap items-center justify-center gap-x-2 gap-y-1 rounded-2xl border border-border bg-background/95 px-3.5 py-1.5 text-center text-xs text-foreground shadow-md backdrop-blur sm:rounded-full"
          style={THREAD_COLUMN_CENTER_STYLE}
        >
          <span>
            {pendingReveal.errorCode === "stale_history_cursor"
              ? t("thread.promptNavigator.staleHistory", {
                  defaultValue: "History changed since this list loaded.",
                })
              : pendingReveal.errorCode === "prompt_not_found"
                ? t("thread.promptNavigator.notFound", {
                    defaultValue: "That prompt is no longer in this chat.",
                  })
                : t("thread.promptNavigator.revealFailed", {
                    defaultValue: "Could not load that prompt.",
                  })}
          </span>
          {pendingReveal.errorCode === "stale_history_cursor" && onGoToLatest ? (
            <Button
              type="button"
              variant="ghost"
              size="sm"
              className="h-6 px-2 text-xs"
              onClick={() => {
                onDismissRevealError?.();
                pendingGoToLatestScrollRef.current = true;
                void onGoToLatest();
              }}
            >
              {t("thread.goToLatest", { defaultValue: "Go to latest" })}
            </Button>
          ) : pendingReveal.errorCode !== "prompt_not_found" && onRetryReveal ? (
            <Button
              type="button"
              variant="ghost"
              size="sm"
              className="h-6 px-2 text-xs"
              onClick={onRetryReveal}
            >
              {t("thread.generatedAssets.retry")}
            </Button>
          ) : null}
          {onDismissRevealError ? (
            <Button
              type="button"
              variant="ghost"
              size="sm"
              className="h-6 px-2 text-xs text-muted-foreground"
              onClick={onDismissRevealError}
            >
              {t("common.dismiss", { defaultValue: "Dismiss" })}
            </Button>
          ) : null}
        </div>
      ) : null}

      {hasMessages && !obscured && showPromptRail ? (
        <PromptRail
          messages={visibleMessages}
          scrollRef={scrollRef}
          bottomOffset={scrollButtonBottom}
          onJumpToPrompt={jumpToUserPrompt}
          sessionPrompts={sessionPrompts}
          totalPromptCount={sessionPromptTotal}
          hasMoreBefore={hasMoreBefore}
          loadingOlder={loadingOlder}
          onLoadOlder={onLoadOlder ? loadEarlierMessages : undefined}
          hasMoreAfter={hasMoreAfter}
          hasMorePromptsBefore={hasMorePromptsBefore}
          loadingMorePrompts={loadingMorePrompts}
          onLoadMorePrompts={onLoadMorePrompts}
          onRevealPrompt={onRevealPrompt}
          pendingReveal={pendingReveal}
          sessionTurns={sessionTurns}
          totalTurnCount={sessionTurnTotal}
          onNeedSessionTurns={onNeedSessionTurns}
          onJumpToTurn={onJumpToTurn}
        />
      ) : null}

      {scrollButtonPresence.value && (
        <div
          className="thread-column-position absolute z-20 -translate-x-1/2"
          style={{ ...THREAD_COLUMN_CENTER_STYLE, bottom: scrollButtonBottom }}
          // Leaving: keep it painted for the fade, but out of reach.
          aria-hidden={scrollButtonPresence.open ? undefined : true}
        >
          <Button
            ref={scrollButtonRef}
            variant="outline"
            size={hasMoreAfter ? "sm" : "icon"}
            data-state={scrollButtonPresence.open ? "open" : "closed"}
            tabIndex={scrollButtonPresence.open ? undefined : -1}
            data-tail-activity={tailActivityPending || (hasMoreAfter && isStreaming) ? "true" : undefined}
            onClick={() => {
              if (hasMoreAfter && onGoToLatest) {
                pendingGoToLatestScrollRef.current = true;
                void onGoToLatest();
                return;
              }
              scrollToBottom(true, { force: true });
            }}
            className={cn(
              hasMoreAfter
                ? "h-8 gap-1.5 rounded-full px-3 text-xs shadow-md"
                : "h-8 w-8 rounded-full shadow-md",
              "bg-background/90 backdrop-blur",
              "duration-150 ease-out",
              "data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=open]:zoom-in-95 data-[state=open]:slide-in-from-bottom-1",
              "data-[state=closed]:pointer-events-none data-[state=closed]:animate-out data-[state=closed]:fade-out-0",
              "data-[state=closed]:zoom-out-95 data-[state=closed]:slide-out-to-bottom-1 data-[state=closed]:fill-mode-forwards",
            )}
            aria-label={hasMoreAfter
              ? t("thread.goToLatest", { defaultValue: "Go to latest" })
              : t("thread.scrollToBottom")}
          >
            {tailActivityPending || (hasMoreAfter && isStreaming) ? (
              <span
                aria-hidden
                className="h-2 w-2 rounded-full bg-primary"
              />
            ) : null}
            {hasMoreAfter ? (
              <span>{t("thread.goToLatest", { defaultValue: "Go to latest" })}</span>
            ) : null}
            <ArrowDown className="h-4 w-4" />
          </Button>
        </div>
      )}
    </div>
  );
});
