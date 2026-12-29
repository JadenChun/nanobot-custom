import type { SettingsPayload } from "@/lib/types";

export type SettingsNavSectionKey =
  | "general"
  | "models"
  | "capabilities"
  | "apps"
  | "skills"
  | "channels"
  | "folders"
  | "remote_access"
  | "about";

export type SettingsSectionKey =
  | SettingsNavSectionKey
  | "automations"
  | "overview"
  | "appearance"
  | "providers"
  | "image"
  | "voice"
  | "browser"
  | "runtime"
  | "advanced";

export type CapabilitiesTabKey = "web" | "image" | "voice";
export type ModelsTabKey = "presets" | "providers";

export function canonicalSettingsSection(
  section: SettingsSectionKey,
): SettingsNavSectionKey | "automations" {
  switch (section) {
    case "general":
    case "appearance":
      return "general";
    case "models":
    case "providers":
      return "models";
    case "capabilities":
    case "browser":
    case "image":
    case "voice":
      return "capabilities";
    case "folders":
    case "advanced":
      return "folders";
    case "about":
    case "overview":
    case "runtime":
      return "about";
    default:
      return section;
  }
}

export function capabilitiesTabForSection(
  section: SettingsSectionKey,
): CapabilitiesTabKey | null {
  switch (section) {
    case "browser":
      return "web";
    case "image":
      return "image";
    case "voice":
      return "voice";
    default:
      return null;
  }
}

export function modelsTabForSection(
  section: SettingsSectionKey,
): ModelsTabKey | null {
  return section === "providers" ? "providers" : null;
}

type PendingRestartSection = "runtime" | "browser" | "image";
export type PendingRestartSections = Record<PendingRestartSection, boolean>;

export type RestartAwarePayload = {
  requires_restart?: boolean;
  surface?: SettingsPayload["surface"];
  runtime_surface?: SettingsPayload["runtime_surface"];
  runtime_capabilities?: SettingsPayload["runtime_capabilities"];
};

export type ApplySettingsPayload = (
  payload: SettingsPayload,
  options?: { preserveAgentForm?: boolean },
) => void;

export type MaybeRestartHostEngine = (payload: RestartAwarePayload) => Promise<void>;
