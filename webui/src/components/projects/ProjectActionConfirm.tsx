import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { cn } from "@/lib/utils";

interface ProjectActionConfirmProps {
  open: boolean;
  title: string;
  description: string;
  confirmLabel: string;
  keepLabel: string;
  destructive?: boolean;
  busy?: boolean;
  disabled?: boolean;
  changed?: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}

export function ProjectActionConfirm({
  open,
  title,
  description,
  confirmLabel,
  keepLabel,
  destructive = false,
  busy = false,
  disabled = false,
  changed = false,
  onConfirm,
  onCancel,
}: ProjectActionConfirmProps) {
  const { t } = useTranslation();
  const keepRef = useRef<HTMLButtonElement>(null);
  const contentRef = useRef<HTMLDivElement>(null);
  const submittedRef = useRef(false);
  const [submitted, setSubmitted] = useState(false);
  const [invalidated, setInvalidated] = useState(false);
  // Fresh data or a resume must never re-enable an already invalidated decision.
  useEffect(() => {
    if (!open) {
      submittedRef.current = false;
      setSubmitted(false);
      setInvalidated(false);
    } else if (changed) {
      setInvalidated(true);
    }
  }, [open, changed]);
  // Radix AlertDialog deliberately ignores outside interactions. Treat a backdrop
  // pointer press as Keep without changing the shared dialog primitive.
  useEffect(() => {
    if (!open) return;
    const keepOnOutsidePress = (event: PointerEvent) => {
      if (event.target instanceof Node && !contentRef.current?.contains(event.target)) {
        onCancel();
      }
    };
    document.addEventListener("pointerdown", keepOnOutsidePress, true);
    return () => document.removeEventListener("pointerdown", keepOnOutsidePress, true);
  }, [open, onCancel]);
  const cannotConfirm = disabled || busy || submitted || changed || invalidated;

  return (
    <AlertDialog open={open} onOpenChange={(next) => { if (!next) onCancel(); }}>
      <AlertDialogContent
        ref={contentRef}
        className="w-[min(calc(100vw-2rem),24rem)] p-5"
        onOpenAutoFocus={(event) => {
          event.preventDefault();
          keepRef.current?.focus();
        }}
      >
        <AlertDialogHeader>
          <AlertDialogTitle className="break-words [overflow-wrap:anywhere]">
            {title}
          </AlertDialogTitle>
          <AlertDialogDescription className="break-words [overflow-wrap:anywhere]">
            {description}
          </AlertDialogDescription>
        </AlertDialogHeader>
        {changed || invalidated ? (
          <p role="status" className="text-sm text-muted-foreground">
            {t("projects.confirm.changed")}
          </p>
        ) : null}
        <AlertDialogFooter className="!grid grid-cols-1 gap-2 sm:grid-cols-2">
          <AlertDialogCancel ref={keepRef} className="mt-0 min-h-11 min-w-0 whitespace-normal">
            {keepLabel}
          </AlertDialogCancel>
          <AlertDialogAction
            disabled={cannotConfirm}
            onClick={(event) => {
              event.preventDefault();
              if (cannotConfirm || submittedRef.current) return;
              submittedRef.current = true;
              setSubmitted(true);
              onConfirm();
            }}
            className={cn(
              "min-h-11 min-w-0 whitespace-normal",
              destructive && "bg-destructive text-destructive-foreground hover:bg-destructive/90",
            )}
          >
            {confirmLabel}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}
