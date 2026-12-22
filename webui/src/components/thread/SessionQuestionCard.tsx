import { useState } from "react";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import type { SessionQuestion } from "@/lib/api";

export function SessionQuestionCard({ request, onReply }: {
  request: SessionQuestion;
  onReply: (answers: string[][] | null) => Promise<void>;
}) {
  const { t } = useTranslation();
  const [fields, setFields] = useState(() =>
    request.questions.map(() => ({ selected: [] as string[], text: "" })));
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState(false);
  const answers = fields.map(({ selected, text }) =>
    [...new Set([...selected, text.trim()].filter(Boolean))]);

  async function reply(value: string[][] | null) {
    if (busy) return;
    setBusy(true);
    setFailed(false);
    try {
      await onReply(value);
    } catch {
      setFailed(true);
      setBusy(false);
    }
  }

  return (
    <form className="space-y-3 text-sm [overflow-wrap:anywhere]" onSubmit={(event) => {
      event.preventDefault();
      if (answers.every(row => row.length)) void reply(answers);
    }}>
      {request.questions.map((question, index) => {
        const field = fields[index];
        const update = (next: typeof field) =>
          setFields(prev => prev.map((item, i) => i === index ? next : item));
        return (
          <fieldset key={index} disabled={busy} className="min-w-0 space-y-1">
            <legend className="mb-1 font-medium">{question.prompt}</legend>
            {question.options?.map(option => (
              <label key={option.label} className="flex min-h-11 cursor-pointer items-center gap-3 rounded-control px-2 py-1 hover:bg-accent/50 has-[:checked]:bg-accent">
                <input type={question.multiple ? "checkbox" : "radio"}
                  name={request.request_id + "-" + index}
                  checked={field.selected.includes(option.label)}
                  onChange={event => {
                    if (!question.multiple) return update({ selected: [option.label], text: "" });
                    const next = new Set(field.selected);
                    if (event.target.checked) next.add(option.label);
                    else next.delete(option.label);
                    update({ ...field, selected: [...next] });
                  }} />
                <span className="min-w-0">
                  {option.label}
                  {option.recommended && <span className="ml-2 text-xs font-medium text-primary">
                    {t("sessionQuestion.recommended", { defaultValue: "Recommended" })}
                  </span>}
                  {option.description && <span className="block text-xs text-muted-foreground">{option.description}</span>}
                </span>
              </label>
            ))}
            {(!question.options?.length || question.allow_custom) && (
              <Textarea rows={2} maxLength={4000} aria-label={question.prompt}
                placeholder={t("sessionQuestion.custom", { defaultValue: "Type your answer" })}
                value={field.text} onChange={event => update({
                  selected: question.multiple ? field.selected : [], text: event.target.value,
                })} />
            )}
          </fieldset>
        );
      })}
      {failed && <p role="alert" className="text-destructive">
        {t("sessionQuestion.failed", { defaultValue: "Could not send the answer. Try again." })}
      </p>}
      <div className="flex justify-end gap-2">
        <Button type="button" variant="ghost" disabled={busy} onClick={() => void reply(null)}>
          {t("common.cancel", { defaultValue: "Cancel" })}
        </Button>
        <Button type="submit" disabled={busy || answers.some(row => !row.length)}>
          {t("sessionQuestion.submit", { defaultValue: "Submit" })}
        </Button>
      </div>
    </form>
  );
}
