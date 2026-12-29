import { useCallback, useEffect, useRef } from "react";

import {
  canonicalSettingsSection,
  type SettingsSectionKey,
} from "@/components/settings/contracts";
import {
  CLI_APPS_REFRESH_MAX_RETRIES,
  CLI_APPS_REFRESH_RETRY_MS,
} from "@/components/settings/system/AppsSettings";
import type { SystemSettingsState } from "@/components/settings/system/useSystemSettingsState";
import {
  fetchApiService,
  fetchAutomations,
  fetchCliApps,
  fetchInstalledCliApps,
  fetchMcpPresets,
  fetchKohakuFeatures,
} from "@/lib/api";

interface SystemSettingsEffectsOptions {
  state: SystemSettingsState;
  activeSection: SettingsSectionKey;
  developerOpen: boolean;
  getToken: () => string;
  pageVisible: boolean;
}

const MCP_RUNTIME_STATUS_REFRESH_MS = 1_000;

export function useSystemSettingsEffects({
  state,
  activeSection,
  developerOpen,
  getToken,
  pageVisible,
}: SystemSettingsEffectsOptions) {
  const canonicalSection = canonicalSettingsSection(activeSection);
  const {
    appsKindFilter,
    setApiService,
    setApiServiceError,
    setApiServiceLoading,
    setAutomations,
    setAutomationsError,
    setAutomationsLoading,
    setCliApps,
    setCliAppsError,
    setCliAppsLoading,
    setMcpError,
    setMcpPresets,
    setMcpPresetsLoading,
    setKohakuFeatures,
    setKohakuFeaturesError,
    setKohakuFeaturesLoading,
  } = state;
  const hasCliAppsRef = useRef(false);
  const hasFeaturesRef = useRef(false);
  const hasApiServiceRef = useRef(false);
  const hasMcpPresetsRef = useRef(false);
  const hasAutomationsRef = useRef(false);
  hasCliAppsRef.current = state.cliApps !== null;
  hasFeaturesRef.current = state.nanobotFeatures !== null;
  hasApiServiceRef.current = state.apiService !== null;
  hasMcpPresetsRef.current = state.mcpPresets !== null;
  hasAutomationsRef.current = state.automations !== null;

  useEffect(() => {
    if (activeSection !== "apps" || !pageVisible) return;
    let cancelled = false;
    let retry: number | null = null;
    let retryCount = 0;
    const browseCatalog = appsKindFilter === "cli";
    const fetchApps = browseCatalog ? fetchCliApps : fetchInstalledCliApps;
    const loadCliApps = (showLoading: boolean) => {
      if (showLoading) setCliAppsLoading(true);
      fetchApps(getToken())
        .then((payload) => {
          if (cancelled) return;
          if (
            browseCatalog
            && payload.catalog_refresh_pending
            && retryCount < CLI_APPS_REFRESH_MAX_RETRIES
          ) {
            retryCount += 1;
            retry = window.setTimeout(() => {
              retry = null;
              loadCliApps(false);
            }, CLI_APPS_REFRESH_RETRY_MS);
          }
          setCliApps(payload);
          setCliAppsError(null);
          setCliAppsLoading(false);
        })
        .catch((err) => {
          if (!cancelled) {
            setCliAppsError((err as Error).message);
            setCliAppsLoading(false);
          }
        });
    };
    setCliAppsError(null);
    loadCliApps(!hasCliAppsRef.current);
    return () => {
      cancelled = true;
      if (retry !== null) window.clearTimeout(retry);
    };
  }, [activeSection, appsKindFilter, getToken, pageVisible]);

  useEffect(() => {
    if (
      !pageVisible
      || !(
        canonicalSection === "channels"
        || canonicalSection === "models"
        || canonicalSection === "capabilities"
        || (canonicalSection === "about" && developerOpen)
      )
    ) {
      return;
    }
    let cancelled = false;
    let refreshing = false;
    const refresh = async (showLoading = false): Promise<void> => {
      if (refreshing) return;
      refreshing = true;
      if (showLoading) setKohakuFeaturesLoading(true);
      try {
        const payload = await fetchKohakuFeatures(getToken());
        if (!cancelled) {
          setKohakuFeatures(payload);
          setKohakuFeaturesError(null);
        }
      } catch (err) {
        const message = (err as Error).message;
        if (!cancelled && message !== "HTTP 404") setKohakuFeaturesError(message);
      } finally {
        refreshing = false;
        if (!cancelled && showLoading) setKohakuFeaturesLoading(false);
      }
    };
    void refresh(!hasFeaturesRef.current);
    const interval = canonicalSection === "channels"
      ? window.setInterval(() => void refresh(false), 5000)
      : null;
    const refreshOnFocus = () => {
      if (canonicalSection === "channels" && document.visibilityState !== "hidden") {
        void refresh(false);
      }
    };
    window.addEventListener("focus", refreshOnFocus);
    document.addEventListener("visibilitychange", refreshOnFocus);
    return () => {
      cancelled = true;
      if (interval !== null) window.clearInterval(interval);
      window.removeEventListener("focus", refreshOnFocus);
      document.removeEventListener("visibilitychange", refreshOnFocus);
    };
  }, [canonicalSection, developerOpen, getToken, pageVisible]);

  useEffect(() => {
    if (canonicalSection !== "about" || !developerOpen) return;
    let cancelled = false;
    const showLoading = !hasApiServiceRef.current;
    if (showLoading) setApiServiceLoading(true);
    fetchApiService(getToken())
      .then((payload) => {
        if (!cancelled) {
          setApiService(payload);
          setApiServiceError(null);
        }
      })
      .catch((err) => {
        if (!cancelled) setApiServiceError((err as Error).message);
      })
      .finally(() => {
        if (!cancelled && showLoading) setApiServiceLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [canonicalSection, developerOpen, getToken]);

  useEffect(() => {
    if (activeSection !== "apps" || !pageVisible) return;
    let cancelled = false;
    let retry: number | null = null;
    const loadMcpPresets = (showLoading: boolean) => {
      if (showLoading) setMcpPresetsLoading(true);
      fetchMcpPresets(getToken())
        .then((payload) => {
          if (cancelled) return;
          setMcpPresets(payload);
          setMcpError(null);
          if (payload.presets.some((preset) => preset.runtime_status === "connecting")) {
            retry = window.setTimeout(() => {
              retry = null;
              loadMcpPresets(false);
            }, MCP_RUNTIME_STATUS_REFRESH_MS);
          }
        })
        .catch((err) => {
          if (!cancelled) setMcpError((err as Error).message);
        })
        .finally(() => {
          if (!cancelled && showLoading) setMcpPresetsLoading(false);
        });
    };
    loadMcpPresets(!hasMcpPresetsRef.current);
    return () => {
      cancelled = true;
      if (retry !== null) window.clearTimeout(retry);
    };
  }, [activeSection, getToken, pageVisible]);

  const refreshAutomations = useCallback(
    async (showLoading = false) => {
      if (showLoading) setAutomationsLoading(true);
      try {
        const payload = await fetchAutomations(getToken());
        setAutomations(payload);
        setAutomationsError(null);
      } catch (err) {
        setAutomationsError((err as Error).message);
      } finally {
        if (showLoading) setAutomationsLoading(false);
      }
    },
    [getToken],
  );

  useEffect(() => {
    if (activeSection !== "automations" || !pageVisible) return;
    let cancelled = false;
    let refreshing = false;
    const refresh = async (showLoading = false) => {
      if (cancelled || refreshing) return;
      refreshing = true;
      if (showLoading) setAutomationsLoading(true);
      try {
        const payload = await fetchAutomations(getToken());
        if (cancelled) return;
        setAutomations(payload);
        setAutomationsError(null);
      } catch (err) {
        if (!cancelled) setAutomationsError((err as Error).message);
      } finally {
        refreshing = false;
        if (!cancelled && showLoading) setAutomationsLoading(false);
      }
    };
    void refresh(!hasAutomationsRef.current);
    const interval = window.setInterval(() => void refresh(false), 5000);
    const refreshOnFocus = () => void refresh(false);
    window.addEventListener("focus", refreshOnFocus);
    return () => {
      cancelled = true;
      window.clearInterval(interval);
      window.removeEventListener("focus", refreshOnFocus);
    };
  }, [activeSection, getToken, pageVisible]);

  return { refreshAutomations };
}
