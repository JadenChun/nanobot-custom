import { ChevronRight, type LucideIcon } from "lucide-react";
import type { ReactNode } from "react";
import { cn } from "@/lib/utils";

export function PreviewHeading({
  icon: Icon, label, expanded, onToggle, children,
}: {
  icon: LucideIcon;
  label: string;
  expanded: boolean;
  onToggle?: () => void;
  children?: ReactNode;
}) {
  const content = (
    <>
      <Icon className="size-3.5 shrink-0 text-muted-foreground" aria-hidden />
      <span className="min-w-0 flex-1 truncate">{label}</span>
      {children}
    </>
  );
  if (!onToggle) {
    return <h3 className="flex items-center gap-1.5 text-[12.5px] font-medium">{content}</h3>;
  }
  return (
    <h3>
      <button
        type="button"
        aria-label={label}
        aria-expanded={expanded}
        onClick={onToggle}
        className="flex min-h-7 w-full items-center gap-1.5 rounded-lg px-1.5 text-start text-[12.5px] font-medium hover:bg-muted/50 focus-visible:ring-2 focus-visible:ring-ring/40 [@media(pointer:coarse)]:min-h-10"
      >
        {content}
        <ChevronRight aria-hidden className={cn("size-3.5 shrink-0 text-muted-foreground", expanded ? "rotate-90" : "rtl:rotate-180")} />
      </button>
    </h3>
  );
}
