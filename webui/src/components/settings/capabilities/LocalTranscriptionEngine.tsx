import { useCallback, useEffect, useRef, useState } from "react";
import type { Dispatch, SetStateAction } from "react";
import { useTranslation } from "react-i18next";

import { SettingsRow, StatusPill } from "@/components/settings/shared/SettingsControls";
import { Button } from "@/components/ui/button";
import { formControlFocusClassName } from "@/components/ui/form-control";
import { Input } from "@/components/ui/input";
import { fetchLocalTranscriptionStatus, installLocalTranscription } from "@/lib/api";
import type {
  LocalTranscriptionDevice,
  LocalTranscriptionModel,
  LocalTranscriptionStatusPayload,
  TranscriptionSettingsUpdate,
} from "@/lib/types";
import { cn } from "@/lib/utils";
import { useClient } from "@/providers/ClientProvider";

const INSTALL_POLL_MS = 2_000;

export const LOCAL_TRANSCRIPTION_PROVIDER = "local";
export const DEFAULT_LOCAL_TRANSCRIPTION_MODEL = "Qwen/Qwen3-ASR-0.6B";

const selectClassName = cn(
  "h-8 w-[min(300px,70vw)] rounded-full border border-input bg-background px-3 text-[13px] text-foreground transition-colors",
  formControlFocusClassName,
);

function formatGb(mb: number): string {
  const gb = mb / 1024;
  return `${gb >= 10 ? gb.toFixed(0) : gb.toFixed(1)} GB`;
}

function deviceOptionLabel(device: LocalTranscriptionDevice): string {
  if (device.kind === "cuda" && device.memory_mb) {
    return `${device.label} · ${formatGb(device.memory_mb)}`;
  }
  return device.label;
}

/**
 * Loads the local engine status while the local provider is selected and polls
 * while an install is running.
 */
export function useLocalTranscriptionStatus(active: boolean) {
  const { client, getToken } = useClient();
  const [status, setStatus] = useState<LocalTranscriptionStatusPayload | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [installRequested, setInstallRequested] = useState(false);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const refresh = useCallback(
    async (options: { refresh?: boolean } = {}) => {
      setLoading(true);
      try {
        const payload = await fetchLocalTranscriptionStatus(getToken(), options);
        if (!mountedRef.current) return;
        setStatus(payload);
        setError(null);
      } catch (err) {
        if (mountedRef.current) setError((err as Error).message);
      } finally {
        if (mountedRef.current) setLoading(false);
      }
    },
    [getToken],
  );

  useEffect(() => {
    if (!active) return;
    void refresh();
  }, [active, refresh]);

  const installing = installRequested || !!status?.runtime.installing;

  useEffect(() => {
    if (!active || !installing) return;
    const interval = window.setInterval(() => {
      void refresh().then(() => {
        if (mountedRef.current) setInstallRequested(false);
      });
    }, INSTALL_POLL_MS);
    return () => window.clearInterval(interval);
  }, [active, installing, refresh]);

  const install = useCallback(async () => {
    setInstallRequested(true);
    setError(null);
    try {
      await installLocalTranscription(client);
      await refresh();
    } catch (err) {
      if (mountedRef.current) {
        setInstallRequested(false);
        setError((err as Error).message);
      }
    }
  }, [client, refresh]);

  return { status, loading, error, installing, refresh, install };
}

export function LocalTranscriptionRows({
  form,
  models,
  installedHint,
  onChangeForm,
}: {
  form: TranscriptionSettingsUpdate;
  models: LocalTranscriptionModel[];
  installedHint: boolean;
  onChangeForm: Dispatch<SetStateAction<TranscriptionSettingsUpdate>>;
}) {
  const { t } = useTranslation();
  const tx = (key: string, fallback: string, values?: Record<string, unknown>) =>
    t(key, { defaultValue: fallback, ...(values ?? {}) });
  const { status, loading, error, installing, refresh, install } = useLocalTranscriptionStatus(true);

  const runtime = status?.runtime;
  const installed = runtime ? runtime.installed : installedHint;
  const devices = status?.devices ?? [];
  const selectedKnown = devices.some((device) => device.id === form.localDevice);
  const runningDevice = runtime?.engine_device
    ? devices.find((device) => device.id === runtime.engine_device)?.label ?? runtime.engine_device
    : null;
  const lastLogLine = runtime?.install_log.length
    ? runtime.install_log[runtime.install_log.length - 1]
    : null;

  let pill: { tone: "neutral" | "success" | "warning"; text: string };
  if (installing) {
    pill = { tone: "warning", text: tx("settings.voice.local.installing", "Installing…") };
  } else if (!installed) {
    pill = { tone: "neutral", text: tx("settings.voice.local.notInstalled", "Not installed") };
  } else if (runtime?.engine_state === "ready" && runningDevice) {
    pill = {
      tone: "success",
      text: tx("settings.voice.local.runningOn", "Running on {{device}}", { device: runningDevice }),
    };
  } else if (runtime?.engine_state === "starting") {
    pill = { tone: "warning", text: tx("settings.voice.local.starting", "Loading model…") };
  } else if (runtime?.engine_state === "error") {
    pill = { tone: "warning", text: tx("settings.voice.local.engineError", "Engine error") };
  } else {
    pill = { tone: "success", text: tx("settings.voice.local.readyIdle", "Installed · idle") };
  }

  const engineError = runtime?.install_error ?? (runtime?.engine_state === "error" ? runtime.engine_error : null);

  return (
    <>
      <SettingsRow
        title={tx("settings.rows.localEngine", "Local engine")}
        description={tx(
          "settings.help.localEngine",
          "Runs Qwen3-ASR on this computer, so audio never leaves it. The first install downloads PyTorch and the model (several GB).",
        )}
      >
        <div className="flex max-w-[min(420px,80vw)] flex-col items-end gap-1.5">
          <div className="flex flex-wrap items-center justify-end gap-2">
            <StatusPill tone={pill.tone}>{pill.text}</StatusPill>
            {!installed && !installing ? (
              <Button size="sm" variant="outline" onClick={() => void install()} className="rounded-full">
                {runtime?.install_error
                  ? tx("settings.voice.local.retryInstall", "Retry install")
                  : tx("settings.voice.local.install", "Install engine")}
              </Button>
            ) : null}
          </div>
          {installing && lastLogLine ? (
            <p className="max-w-full truncate text-right text-[11px] text-muted-foreground" title={lastLogLine}>
              {lastLogLine}
            </p>
          ) : null}
          {engineError || error ? (
            <p className="max-w-full break-words text-right text-[11px] text-amber-700 dark:text-amber-300">
              {engineError ?? error}
            </p>
          ) : null}
        </div>
      </SettingsRow>
      <SettingsRow
        title={tx("settings.rows.localHardware", "Hardware")}
        description={
          status?.device_source === "system"
            ? tx(
              "settings.help.localHardwareSystem",
              "Where the speech model runs. GPUs listed here are confirmed once the engine is installed.",
            )
            : tx(
              "settings.help.localHardware",
              "Where the speech model runs. Changing it restarts the engine on the next voice message.",
            )
        }
      >
        <div className="flex items-center gap-2">
          <select
            aria-label={tx("settings.rows.localHardware", "Hardware")}
            value={form.localDevice}
            onChange={(event) => onChangeForm((prev) => ({ ...prev, localDevice: event.target.value }))}
            className={selectClassName}
          >
            {devices.length === 0 ? (
              <option value="cpu">CPU</option>
            ) : (
              devices.map((device) => (
                <option key={device.id} value={device.id}>
                  {deviceOptionLabel(device)}
                </option>
              ))
            )}
            {devices.length > 0 && !selectedKnown ? (
              <option value={form.localDevice}>
                {tx("settings.voice.local.deviceMissing", "{{device}} (not detected)", {
                  device: form.localDevice,
                })}
              </option>
            ) : null}
          </select>
          <Button
            size="sm"
            variant="ghost"
            className="rounded-full"
            disabled={loading}
            onClick={() => void refresh({ refresh: true })}
          >
            {tx("settings.voice.local.rescan", "Rescan")}
          </Button>
        </div>
      </SettingsRow>
      <SettingsRow
        title={tx("settings.rows.transcriptionModel", "Model")}
        description={tx(
          "settings.help.localModel",
          "0.6B runs well on a CPU. 1.7B is more accurate but needs a GPU to be fast.",
        )}
      >
        <select
          aria-label={tx("settings.rows.transcriptionModel", "Model")}
          value={form.model}
          onChange={(event) => onChangeForm((prev) => ({ ...prev, model: event.target.value }))}
          className={selectClassName}
        >
          {models.map((model) => (
            <option key={model.id} value={model.id}>
              {model.recommended === "cpu"
                ? tx("settings.voice.local.modelCpu", "{{label}} · CPU friendly · {{size}}", {
                  label: model.label,
                  size: formatGb(model.download_mb),
                })
                : tx("settings.voice.local.modelGpu", "{{label}} · GPU recommended · {{size}}", {
                  label: model.label,
                  size: formatGb(model.download_mb),
                })}
            </option>
          ))}
        </select>
      </SettingsRow>
      {form.localDevice === "cpu" ? (
        <SettingsRow
          title={tx("settings.rows.localThreads", "CPU threads")}
          description={tx(
            "settings.help.localThreads",
            "Limit how many CPU threads transcription may use. Leave empty for automatic.",
          )}
        >
          <Input
            type="number"
            min={1}
            max={256}
            value={form.localThreads ?? ""}
            placeholder={tx("settings.voice.local.threadsAuto", "Auto")}
            onChange={(event) => {
              const raw = event.target.value.trim();
              const parsed = Number(raw);
              onChangeForm((prev) => ({
                ...prev,
                localThreads: raw === "" || !Number.isFinite(parsed) ? null : Math.round(parsed),
              }));
            }}
            className="h-8 w-24 max-w-full rounded-full text-[13px]"
          />
        </SettingsRow>
      ) : null}
      <SettingsRow
        title={tx("settings.rows.localIdleUnload", "Unload when idle")}
        description={tx(
          "settings.help.localIdleUnload",
          "Free the engine's memory after this many idle minutes. 0 keeps it loaded.",
        )}
      >
        <div className="flex items-center gap-2">
          <Input
            type="number"
            min={0}
            max={1440}
            value={form.localIdleUnloadMinutes}
            onChange={(event) => {
              const parsed = Number(event.target.value);
              if (Number.isFinite(parsed)) {
                onChangeForm((prev) => ({ ...prev, localIdleUnloadMinutes: Math.round(parsed) }));
              }
            }}
            className="h-8 w-24 max-w-full rounded-full text-[13px]"
          />
          <span className="text-[12px] text-muted-foreground">{tx("settings.voice.local.minutes", "min")}</span>
        </div>
      </SettingsRow>
    </>
  );
}
