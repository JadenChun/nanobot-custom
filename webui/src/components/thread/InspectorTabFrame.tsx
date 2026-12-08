import * as Dialog from "@radix-ui/react-dialog";
import { X } from "lucide-react";
import { useRef, type ReactNode } from "react";

import { ThreadInspectorDialog } from "@/components/thread/ThreadInspector";
import { Button } from "@/components/ui/button";
import { useMobileBack } from "@/hooks/useMobileBack";

/**
 * Shared chrome for a side-panel tab. Docked, it is just the content column.
 * In the narrow-window modal it adds the titled header with a close button
 * and wraps everything in the full-screen inspector dialog.
 */
export function InspectorTabFrame({
  title,
  description,
  closeLabel,
  modal,
  visible,
  onClose,
  children,
}: {
  title: string;
  description?: string;
  closeLabel: string;
  modal: boolean;
  visible: boolean;
  onClose: () => void;
  children: ReactNode;
}) {
  const closeButtonRef = useRef<HTMLButtonElement>(null);
  // Android Back pops the full-screen tab, like its close button; with several tabs open
  // the reducer then selects the neighbour, so Back unwinds in opening order.
  useMobileBack(() => {
    onClose();
    return true;
  }, modal && visible);
  const content = (
    <div className="flex min-h-0 w-full min-w-0 flex-1 flex-col">
      {modal ? (
        <div className="flex items-center justify-between border-b border-border/60 px-4 py-2">
          <Dialog.Title className="text-sm font-medium">{title}</Dialog.Title>
          <Dialog.Description className="sr-only">{description ?? title}</Dialog.Description>
          <Button
            ref={closeButtonRef}
            type="button"
            variant="ghost"
            size="icon"
            className="size-8"
            aria-label={closeLabel}
            onClick={onClose}
          >
            <X className="size-4" aria-hidden />
          </Button>
        </div>
      ) : null}
      {children}
    </div>
  );
  if (!modal) return content;
  if (!visible) return null;
  return (
    <ThreadInspectorDialog focusRef={closeButtonRef} onClose={onClose}>
      {content}
    </ThreadInspectorDialog>
  );
}
