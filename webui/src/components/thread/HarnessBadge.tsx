import type { ChatHarness } from "@/lib/types";

export function HarnessBadge({ harness }: { harness?: ChatHarness | null }) {
  if (harness === "claude_sdk") {
    return (
      <span className="shrink-0 rounded-md border border-amber-600/30 bg-amber-600/10 px-1.5 py-0.5 text-[10px] font-medium leading-none text-amber-800 dark:text-amber-200">
        Claude
      </span>
    );
  }
  if (harness === "antigravity_acp") {
    return (
      <span className="inline-flex shrink-0 items-center gap-1 rounded-md border border-sky-600/30 bg-sky-600/10 px-1.5 py-0.5 text-[10px] font-medium leading-none text-sky-800 dark:text-sky-200">
        <img
          src="/brand/antigravity.svg"
          alt=""
          aria-hidden
          draggable={false}
          className="h-2.5 w-2.5 shrink-0 select-none object-contain"
        />
        Antigravity
      </span>
    );
  }
  return null;
}
