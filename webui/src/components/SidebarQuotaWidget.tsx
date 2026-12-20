import { useCallback, useEffect, useState } from "react";
import { Gauge, RefreshCw } from "lucide-react";
import { useTranslation } from "react-i18next";

import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { fetchSettingsUsage } from "@/lib/api";
import type {
  ProviderQuota,
  ProviderQuotaBucket,
  ProviderQuotaGroup,
} from "@/lib/types";
import { cn } from "@/lib/utils";
import { useClient } from "@/providers/ClientProvider";

const CACHE_TTL_MS = 60_000;
const POLL_INTERVAL_MS = 180_000;

interface QuotaCacheEntry {
  token: string;
  quotas: ProviderQuota[];
  fetchedAt: number;
  inFlight: Promise<ProviderQuota[]> | null;
}

let quotaCache: QuotaCacheEntry | null = null;
const quotaListeners = new Set<(quotas: ProviderQuota[]) => void>();

export function resetSidebarQuotaCacheForTests(): void {
  quotaCache = null;
  quotaListeners.clear();
}

function getOrResetCache(token: string): QuotaCacheEntry {
  if (!quotaCache || quotaCache.token !== token) {
    quotaCache = {
      token,
      quotas: [],
      fetchedAt: 0,
      inFlight: null,
    };
  }
  return quotaCache;
}

async function loadQuotas(
  token: string,
  forceRefresh: boolean,
): Promise<ProviderQuota[]> {
  if (!token) return [];
  const entry = getOrResetCache(token);
  const now = Date.now();
  if (!forceRefresh && entry.fetchedAt > 0 && now - entry.fetchedAt < CACHE_TTL_MS) {
    return entry.quotas;
  }
  if (entry.inFlight) {
    if (!forceRefresh) return entry.inFlight;
    await entry.inFlight.catch(() => {});
  }
  const request = fetchSettingsUsage(token, "", {
    includeQuotas: true,
    refresh: forceRefresh,
  })
    .then((payload) => {
      const next = Array.isArray(payload.provider_quotas)
        ? payload.provider_quotas
        : [];
      if (quotaCache && quotaCache.token === token) {
        quotaCache.quotas = next;
        quotaCache.fetchedAt = Date.now();
      }
      quotaListeners.forEach((listener) => listener(next));
      return next;
    })
    .finally(() => {
      if (quotaCache && quotaCache.token === token && quotaCache.inFlight === request) {
        quotaCache.inFlight = null;
      }
    });
  entry.inFlight = request;
  return request;
}

function shortenProviderLabel(quota: ProviderQuota): string {
  if (quota.provider === "antigravity") return "Antigravity";
  return quota.label;
}

function shortenGroupName(name: string): string {
  const trimmed = name.trim();
  if (/^gemini\s+models?$/i.test(trimmed)) return "Gemini";
  if (/^claude\s+and\s+gpt\s+models?$/i.test(trimmed)) return "Claude & GPT";
  return trimmed.replace(/\s+models?$/i, "");
}

function shortBucketLabel(bucket: ProviderQuotaBucket): string {
  if (bucket.window === "5h") return "5h";
  if (bucket.window === "weekly") return "wk";
  return bucket.label.toLowerCase();
}

function activeBuckets(group: ProviderQuotaGroup): ProviderQuotaBucket[] {
  return group.buckets.filter((bucket) => !bucket.disabled);
}

function lowestActivePercent(groups: readonly ProviderQuotaGroup[]): number | null {
  let lowest: number | null = null;
  for (const group of groups) {
    for (const bucket of activeBuckets(group)) {
      const pct = Math.max(0, Math.min(100, Math.round(bucket.remaining_percent)));
      if (lowest === null || pct < lowest) lowest = pct;
    }
  }
  return lowest;
}

function toneForPercent(pct: number): { bar: string; text: string; dot: string } {
  if (pct <= 10) {
    return {
      bar: "bg-rose-500",
      text: "text-rose-600 dark:text-rose-400",
      dot: "bg-rose-500",
    };
  }
  if (pct <= 30) {
    return {
      bar: "bg-amber-500",
      text: "text-amber-600 dark:text-amber-400",
      dot: "bg-amber-500",
    };
  }
  return {
    bar: "bg-emerald-500",
    text: "text-emerald-600 dark:text-emerald-400",
    dot: "bg-emerald-500",
  };
}

function formatResetCountdown(resetTime: string | null): string | null {
  if (!resetTime) return null;
  const targetMs = Date.parse(resetTime);
  if (!Number.isFinite(targetMs)) return null;
  const remainingMs = targetMs - Date.now();
  if (remainingMs <= 0) return null;
  const totalMinutes = Math.floor(remainingMs / 60_000);
  if (totalMinutes < 1) return "Resets in <1m";
  const days = Math.floor(totalMinutes / (60 * 24));
  const hours = Math.floor((totalMinutes % (60 * 24)) / 60);
  const minutes = totalMinutes % 60;
  if (days > 0) return `Resets in ${days}d ${hours}h`;
  if (hours > 0) return `Resets in ${hours}h ${minutes}m`;
  return `Resets in ${minutes}m`;
}

export function SidebarQuotaWidget({
  collapsed = false,
  enabled = true,
}: {
  collapsed?: boolean;
  enabled?: boolean;
}) {
  const { t } = useTranslation();
  const { client, getToken } = useClient();
  const [quotas, setQuotas] = useState<ProviderQuota[]>(() => {
    const token = enabled ? getToken() : "";
    return token && quotaCache?.token === token ? quotaCache.quotas : [];
  });
  const [refreshing, setRefreshing] = useState(false);

  const fetchLatest = useCallback(
    async (forceRefresh = false) => {
      if (!enabled) return;
      const token = getToken();
      if (!token) return;
      if (forceRefresh) setRefreshing(true);
      try {
        const next = await loadQuotas(token, forceRefresh);
        setQuotas(next);
      } catch {
        // Quota display is optional and must not interrupt navigation.
      } finally {
        if (forceRefresh) setRefreshing(false);
      }
    },
    [enabled, getToken],
  );

  useEffect(() => {
    if (!enabled) {
      setQuotas([]);
      return;
    }
    const listener = (next: ProviderQuota[]) => setQuotas(next);
    quotaListeners.add(listener);
    void fetchLatest(false);

    const offStatus = client.onStatus((status) => {
      if (status === "open") {
        void fetchLatest(false);
      }
    });
    const refreshIfVisible = () => {
      if (document.visibilityState === "visible") {
        void fetchLatest(false);
      }
    };
    window.addEventListener("focus", refreshIfVisible);
    document.addEventListener("visibilitychange", refreshIfVisible);
    const interval = window.setInterval(refreshIfVisible, POLL_INTERVAL_MS);

    return () => {
      quotaListeners.delete(listener);
      offStatus();
      window.removeEventListener("focus", refreshIfVisible);
      document.removeEventListener("visibilitychange", refreshIfVisible);
      window.clearInterval(interval);
    };
  }, [client, enabled, fetchLatest]);

  if (!enabled || quotas.length === 0) return null;

  const primary = quotas[0];
  const overallLowest = lowestActivePercent(quotas.flatMap((quota) => quota.groups));
  const overallTone = toneForPercent(overallLowest ?? 100);
  const triggerSummary =
    overallLowest === null
      ? shortenProviderLabel(primary)
      : `${shortenProviderLabel(primary)} quota: ${overallLowest}% lowest remaining`;

  return (
    <div className={cn("px-2 pb-1.5 pt-1", collapsed && "flex w-14 justify-center px-0")}>
      <Popover>
        <PopoverTrigger asChild>
          {collapsed ? (
            <button
              type="button"
              data-testid="sidebar-quota-widget"
              aria-label={triggerSummary}
              title={triggerSummary}
              className="touch-target relative flex h-9 w-9 items-center justify-center rounded-xl text-sidebar-foreground/80 transition-colors hover:bg-sidebar-accent/75 hover:text-sidebar-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/60"
            >
              <Gauge className="h-4 w-4" aria-hidden />
              <span
                className={cn(
                  "absolute right-1.5 top-1.5 h-2 w-2 rounded-full ring-2 ring-sidebar",
                  overallTone.dot,
                )}
                aria-hidden
              />
            </button>
          ) : (
            <button
              type="button"
              data-testid="sidebar-quota-widget"
              aria-label={triggerSummary}
              className="touch-target w-full rounded-xl border border-sidebar-border/60 bg-sidebar-accent/35 px-2.5 py-2 text-left transition-colors hover:bg-sidebar-accent/65 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/60"
            >
              <div className="flex items-center justify-between gap-2 text-[11px]">
                <span className="flex min-w-0 items-center gap-1.5 font-medium text-sidebar-foreground/90">
                  <Gauge className="h-3.5 w-3.5 shrink-0 text-muted-foreground" aria-hidden />
                  <span className="truncate">{shortenProviderLabel(primary)}</span>
                </span>
                {overallLowest !== null ? (
                  <span className={cn("shrink-0 font-semibold tabular-nums", overallTone.text)}>
                    {overallLowest}%
                  </span>
                ) : null}
              </div>
              <div className="mt-1.5 space-y-1.5">
                {primary.groups.map((group) => {
                  const active = activeBuckets(group);
                  const groupLowest = lowestActivePercent([group]) ?? 0;
                  const groupTone = toneForPercent(groupLowest);
                  const summary =
                    active.length > 0
                      ? active
                          .map((bucket) => `${shortBucketLabel(bucket)} ${bucket.remaining_percent}%`)
                          .join(" · ")
                      : t("sidebar.quota.paused", { defaultValue: "Paused" });
                  return (
                    <div key={group.name} className="space-y-0.5">
                      <div className="flex items-center justify-between gap-2 text-[10.5px] leading-tight">
                        <span className="truncate text-muted-foreground">
                          {shortenGroupName(group.name)}
                        </span>
                        <span className="shrink-0 tabular-nums text-sidebar-foreground/85">
                          {summary}
                        </span>
                      </div>
                      <div className="h-1 w-full overflow-hidden rounded-full bg-sidebar-foreground/10">
                        <div
                          className={cn("h-full rounded-full transition-[width]", groupTone.bar)}
                          style={{ width: `${groupLowest}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </button>
          )}
        </PopoverTrigger>
        <PopoverContent
          side={collapsed ? "right" : "top"}
          align="start"
          sideOffset={8}
          className="w-[min(calc(100vw-2rem),18rem)] p-3"
        >
          <div className="space-y-3">
            {quotas.map((quota) => (
              <div key={quota.provider} className="space-y-2.5">
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <p className="truncate text-[12.5px] font-semibold text-foreground">
                      {quota.label}
                    </p>
                    {quota.account ? (
                      <p className="truncate text-[11px] text-muted-foreground">
                        {quota.account}
                      </p>
                    ) : null}
                  </div>
                  <button
                    type="button"
                    aria-label={t("sidebar.quota.refresh", { defaultValue: "Refresh quota" })}
                    disabled={refreshing}
                    onClick={() => void fetchLatest(true)}
                    className="touch-target inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-accent hover:text-foreground disabled:opacity-50"
                  >
                    <RefreshCw
                      className={cn("h-3.5 w-3.5", refreshing && "animate-spin")}
                      aria-hidden
                    />
                  </button>
                </div>
                <div className="space-y-2.5">
                  {quota.groups.map((group) => (
                    <div key={group.name} className="space-y-1.5">
                      <p className="text-[11px] font-medium text-muted-foreground">
                        {group.name}
                      </p>
                      <div className="space-y-1.5">
                        {group.buckets.map((bucket) => {
                          const pct = Math.max(0, Math.min(100, Math.round(bucket.remaining_percent)));
                          const tone = toneForPercent(pct);
                          const resetLabel = formatResetCountdown(bucket.reset_time);
                          return (
                            <div key={bucket.id} className="space-y-1">
                              <div className="flex items-center justify-between gap-2 text-[11.5px]">
                                <span className="text-foreground/90">{bucket.label}</span>
                                <span
                                  className={cn(
                                    "tabular-nums",
                                    bucket.disabled
                                      ? "text-muted-foreground"
                                      : cn("font-medium", tone.text),
                                  )}
                                >
                                  {bucket.disabled
                                    ? t("sidebar.quota.paused", { defaultValue: "Paused" })
                                    : `${pct}%`}
                                </span>
                              </div>
                              <div className="h-1.5 w-full overflow-hidden rounded-full bg-muted">
                                <div
                                  className={cn(
                                    "h-full rounded-full transition-[width]",
                                    bucket.disabled ? "bg-muted-foreground/30" : tone.bar,
                                  )}
                                  style={{ width: `${bucket.disabled ? 0 : pct}%` }}
                                />
                              </div>
                              {resetLabel ? (
                                <p className="text-[10.5px] text-muted-foreground">
                                  {resetLabel}
                                </p>
                              ) : null}
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </PopoverContent>
      </Popover>
    </div>
  );
}
