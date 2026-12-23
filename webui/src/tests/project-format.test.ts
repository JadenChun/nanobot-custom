import { afterEach, describe, expect, it, vi } from "vitest";
import i18n from "@/i18n";
import {
  formatActivityDirection,
  formatModelMetadata,
  formatObservedTimestamp,
  formatSettlementResult,
  formatStripSummary,
} from "@/components/projects/project-format";
import { formatHeldReason, formatProjectReason } from "@/components/projects/project-reasons";
import type { ProjectsOverviewResponse } from "@/lib/projects-types";

const t = i18n.getFixedT("en");
const now = new Date(2026, 11, 16, 12, 0);

afterEach(() => vi.useRealTimers());

describe("project observation dates", () => {
  it.each(["en", "fr", "ja", "pt-BR"])("uses %s and only omits the date for today", locale => {
    vi.useFakeTimers();
    vi.setSystemTime(now);
    const today = new Date(2026, 11, 16, 9, 5);
    const yesterday = new Date(2026, 11, 15, 9, 5);
    const lastYear = new Date(2025, 11, 16, 9, 5);
    const tomorrow = new Date(2026, 11, 17, 9, 5);
    expect(formatObservedTimestamp(today.toISOString(), locale)).toBe(
      new Intl.DateTimeFormat(locale, { hour: "2-digit", minute: "2-digit" }).format(today),
    );
    for (const date of [yesterday, lastYear, tomorrow]) {
      const formatted = formatObservedTimestamp(date.toISOString(), locale);
      expect(formatted).toBe(new Intl.DateTimeFormat(locale, { dateStyle: "short", timeStyle: "short" }).format(date));
      expect(formatted).not.toBe(formatObservedTimestamp(today.toISOString(), locale));
    }
  });

  it("compares local calendar days across midnight", () => {
    const justAfterMidnight = new Date(2026, 11, 16, 0, 1);
    const justBeforeMidnight = new Date(2026, 11, 15, 23, 59);
    expect(formatObservedTimestamp(justBeforeMidnight.toISOString(), "en", justAfterMidnight)).toBe(
      new Intl.DateTimeFormat("en", { dateStyle: "short", timeStyle: "short" }).format(justBeforeMidnight),
    );
  });

  it.each([null, "", "not-a-date"])("omits invalid or missing timestamps (%s)", value => {
    expect(formatObservedTimestamp(value, "en", now)).toBeNull();
  });
});

describe("project labels", () => {
  it.each([
    ["mixed_history_rejected", "Chat contains incompatible history"],
    ["source_metadata_unavailable", "Chat information unavailable"],
    ["active_turn_in_progress", "Worker busy"],
    ["pending_approvals_present", "Chat is waiting for approval"],
    ["workspace_scope_mismatch", "Workspace access does not match"],
    ["project_archived", "Project is archived"],
    ["future_code", "Unavailable"],
    ["toString", "Unavailable"],
    ["__proto__", "Unavailable"],
    [null, "Unavailable"],
  ])("translates a reason without exposing its code (%s)", (reason, expected) => {
    expect(formatProjectReason(reason, t)).toBe(expected);
  });

  it("translates known subjects and uses a generic label for unknown subjects", () => {
    const fr = i18n.getFixedT("fr");
    expect(formatHeldReason("Held · budget changed", fr)).toBe("En attente · le budget a changé");
    expect(formatHeldReason("Held · private_client_name changed", fr)).toBe("En attente · Les informations requises ont changé");
    expect(formatHeldReason("future_code", fr)).toBe("En attente · Indisponible");
  });

  it("localizes generated format labels while preserving user content", () => {
    const fr = i18n.getFixedT("fr");
    expect(formatActivityDirection({ state: "idle", direction: null, direction_sequence: null, run_id: null, turn_id: null, started_at: null, can_stop: false }, fr).text).toBe("Inactif");
    expect(formatActivityDirection({ state: "running", direction: "Review my draft", direction_sequence: null, run_id: null, turn_id: null, started_at: null, can_stop: false }, fr).text).toBe("Review my draft");
    expect(formatModelMetadata("strata", "local", fr)).toBe("strata · Local");
    expect(formatSettlementResult({ settlement_status: "stopped", last_result_summary: "Draft saved",
      last_result_at: null, next_action: null, last_settled_at: null, last_settled_disposition: null, evidence_status: "none" }, fr)).toBe("Exécution arrêtée · Draft saved");
  });

  it("uses plural forms for the live summary", () => {
    const overview: ProjectsOverviewResponse = {
      observed_at: "", freshness: { active_refresh_ms: 5000, idle_refresh_ms: 30000,
        active_stale_ms: 10000, idle_stale_ms: 60000 }, has_active_runs: true,
      active_run_count: 3, needs_attention_count: 2, top_attention: null,
      projects: [], next_cursor: null, total_projects: 0,
    };
    expect(formatStripSummary(overview, t)).toBe("3 running · 2 need you");
    expect(formatStripSummary({ ...overview, running_run_count: 1 }, t)).toBe("1 running · 2 need you");
    expect(formatStripSummary(overview, i18n.getFixedT("es"))).toBe("3 en ejecución · 2 te necesitan");
    expect(formatStripSummary({ ...overview, active_run_count: 0, needs_attention_count: 1 }, i18n.getFixedT("es"))).toBe("1 te necesita");
  });
});
