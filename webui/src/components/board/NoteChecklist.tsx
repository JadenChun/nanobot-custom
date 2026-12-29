import { Plus, X } from "lucide-react";
import { useRef } from "react";
import { useTranslation } from "react-i18next";

// Keep the existing Markdown storage format, including indentation and bullet style.
export function NoteChecklist({ body, onChange }: {
  body: string;
  onChange: (body: string) => void;
}) {
  const { t } = useTranslation();
  const inputs = useRef<Array<HTMLInputElement | null>>([]);
  const lines = body ? body.split("\n") : [];
  const focus = (index: number) => requestAnimationFrame(() => inputs.current[index]?.focus());

  function update(index: number, line: string | null) {
    const next = [...lines];
    next.splice(index, 1, ...(line === null ? [] : [line]));
    onChange(next.join("\n"));
    if (line === null) focus(index);
  }

  return (
    <div className="min-h-48">
      {[...lines, ""].map((line, i) => {
        const prefix = line.match(/^\s*[-*] \[[ xX]\] /)?.[0] ?? "- [ ] ";
        const checked = /\[x\]/i.test(prefix);
        const adding = i === lines.length;
        const value = line.slice(prefix.length);
        const label = t("board.listItem") + " " + (i + 1);
        return (
          <div key={i} className="flex min-h-11 items-center gap-2">
            {adding ? (
              <Plus className="pointer-events-none mx-2 size-5 shrink-0 text-muted-foreground" aria-hidden />
            ) : (
              <label className="flex size-9 shrink-0 items-center justify-center">
                <input type="checkbox" className="size-5 accent-foreground" checked={checked}
                  aria-label={value || label}
                  onChange={() => update(i, line.replace(/\[[ xX]\]/, checked ? "[ ]" : "[x]"))} />
              </label>
            )}
            <input data-list-item ref={el => { inputs.current[i] = el; }} aria-label={label}
              className={"min-h-11 min-w-0 flex-1 border-b border-transparent bg-transparent text-base outline-none focus:border-border " +
                (checked ? "text-muted-foreground line-through" : "")}
              placeholder={t("board.listItem")} value={value}
              maxLength={Math.max(0, 16000 - body.length + value.length - (adding ? prefix.length + Number(i > 0) : 0))}
              onChange={e => update(i, prefix + e.target.value)}
              onKeyDown={e => {
                if (e.nativeEvent.isComposing) return;
                if (e.key === "Enter" && !adding) {
                  e.preventDefault();
                  focus(i + 1);
                } else if (e.key === "Backspace" && !value && !adding) {
                  e.preventDefault();
                  update(i, null);
                }
              }} />
            {!adding && (
              <button type="button" aria-label={t("board.removeItem") + " " + (i + 1)}
                className="touch-target flex size-9 shrink-0 items-center justify-center rounded-md text-muted-foreground hover:bg-accent"
                onClick={() => update(i, null)}>
                <X className="size-4" aria-hidden />
              </button>
            )}
          </div>
        );
      })}
    </div>
  );
}
