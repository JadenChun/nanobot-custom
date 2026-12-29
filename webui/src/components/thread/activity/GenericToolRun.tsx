import {
  AlertCircle,
  FileSearch,
  FolderOpen,
  ListTree,
  MemoryStick,
  Play,
  type LucideIcon,
} from "lucide-react";
import { useMemo } from "react";

import { FileReferenceChip } from "@/components/FileReferenceChip";
import {
  ActivityDetailPanel,
  ActivityDisclosureStep,
  hasActivityDetailContent,
  type ActivityDetailContent,
  type ActivityDetailField,
  type ActivityDetailItem,
} from "@/components/thread/activity/ActivityDisclosureStep";
import { ActivityStep } from "@/components/thread/activity/ActivityStep";
import { compactActivityPath, redactActivityText } from "@/components/thread/activity/activity-text";
import {
  describeGenericToolRun,
  type GenericToolRunItem,
  type GenericToolStatus,
  type ToolFamily,
} from "@/components/thread/activity/generic-tool-model";

interface GenericToolRunModel {
  status: GenericToolStatus;
  label: string;
  detail: string;
  aside: string;
  icon: LucideIcon;
}

export function GenericToolRun({
  items,
  onOpenFilePreview,
}: {
  items: GenericToolRunItem[];
  onOpenFilePreview?: (path: string) => void;
}) {
  const model = useMemo(() => buildModel(items), [items]);
  const detail = useMemo(() => buildGenericToolDetail(items), [items]);
  const hasDetails = hasActivityDetailContent(detail);

  const single = items.length === 1 ? items[0] : undefined;
  const singleReadPath = single?.trace.family === "read" && !single.trace.collectedSource
    ? single.trace.fields.find((field) => field.key === "path" || field.key === "file_path")?.value
    : undefined;
  if (single && singleReadPath) {
    const lineRange = single.trace.lineRange;
    const aria = [model.label, singleReadPath, lineRange].filter(Boolean).join(" ");
    return (
      <ActivityStep
        active={model.status === "running"}
        tone={model.status === "error" ? "error" : model.status === "done" ? "success" : "active"}
        ariaLabel={aria}
        label={(
          <span className="flex min-w-0 items-center gap-1.5 overflow-hidden whitespace-nowrap">
            <span className="shrink-0">{model.label}</span>
            <FileReferenceChip
              path={singleReadPath}
              previewPath={singleReadPath}
              display="name"
              onOpen={onOpenFilePreview}
              active={model.status === "running"}
              className="min-w-0"
              textClassName="truncate text-[13px]"
              testId="activity-read-file-reference"
            />
            {lineRange ? (
              <span className="shrink-0 text-[12.5px] font-normal tabular-nums text-muted-foreground/60">
                {lineRange}
              </span>
            ) : null}
          </span>
        )}
      />
    );
  }

  const action = [model.label, model.detail].filter(Boolean).join(" ");
  const label = model.aside ? `${action} · ${model.aside}` : action;

  return (
    <ActivityDisclosureStep
      icon={model.status === "error" ? AlertCircle : model.icon}
      active={model.status === "running"}
      tone={model.status === "error" ? "error" : model.status === "done" ? "success" : "active"}
      label={label}
      hasDetails={hasDetails}
    >
      {hasDetails ? <ActivityDetailPanel detail={detail} scrollable={false} /> : null}
    </ActivityDisclosureStep>
  );
}

function buildModel(items: GenericToolRunItem[]): GenericToolRunModel {
  const family = items[0]?.trace.family ?? "generic";
  const presentation = describeGenericToolRun(items);
  return {
    ...presentation,
    icon: activityIcon(family),
  };
}

function buildGenericToolDetail(items: GenericToolRunItem[]): ActivityDetailContent {
  if (items.length > 1) {
    const detailItems: ActivityDetailItem[] = items.map((item) => {
      const primary = item.trace.fields[0]?.value
        ? compactActivityPath(redactActivityText(item.trace.fields[0].value))
        : item.trace.name;
      const extra = item.trace.fields
        .slice(1)
        .map((field) => `${field.key.replace(/_/g, " ")}: ${compactActivityPath(redactActivityText(field.value))}`)
        .join(" · ");
      const meta = [item.trace.lineRange, extra || (item.status === "error" ? "failed" : undefined)]
        .filter(Boolean)
        .join(" · ");
      return {
        title: primary,
        meta: meta || undefined,
        error: item.error,
      };
    });
    return { items: detailItems };
  }

  const single = items[0];
  if (!single) return {};
  const fields: ActivityDetailField[] = single.trace.fields.map((field) => ({
    label: field.key.replace(/_/g, " "),
    value: compactActivityPath(redactActivityText(field.value)),
    mono: /path|file|url|pattern|glob|key/i.test(field.key),
  }));
  return {
    ...(fields.length > 0 ? { fields } : {}),
    ...(single.error ? { error: single.error } : {}),
  };
}

function activityIcon(family: ToolFamily): LucideIcon {
  if (family === "content-search" || family === "file-search") return FileSearch;
  if (family === "list") return ListTree;
  if (family === "read") return FolderOpen;
  if (family === "memory") return MemoryStick;
  return Play;
}
