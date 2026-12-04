import { useTranslation } from "react-i18next";

import {
  PresetProviderIcon,
  compactModelName,
  effortLabel,
} from "@/components/thread/ModelPresetBadge";

/** Read-only model chip for a delegated child, styled like the composer's model pill. */
export function ChildModelBadge({
  model,
  reasoningEffort,
}: {
  model: string;
  reasoningEffort?: string | null;
}) {
  const { t } = useTranslation();
  const name = compactModelName(model) ?? model;
  const effort = reasoningEffort
    ? t(`thread.composer.reasoningEfforts.${reasoningEffort}`, {
      defaultValue: effortLabel(reasoningEffort),
    })
    : null;
  const label = t("thread.delegatedChild.model", { defaultValue: "Model" });
  return (
    <span
      data-testid="delegated-child-model"
      title={[model, effort].filter(Boolean).join(" · ")}
      aria-label={`${label}: ${[name, effort].filter(Boolean).join(", ")}`}
      className="inline-flex min-w-0 max-w-full items-center gap-1 rounded-md border border-border/70 bg-muted/30 py-0.5 pe-1.5 ps-1 text-[11px] font-medium leading-4 text-muted-foreground"
    >
      <PresetProviderIcon label={model} modelDetail={model} isHero />
      <span className="min-w-0 truncate">{name}</span>
      {effort ? <span className="shrink-0 text-muted-foreground/70">· {effort}</span> : null}
    </span>
  );
}
