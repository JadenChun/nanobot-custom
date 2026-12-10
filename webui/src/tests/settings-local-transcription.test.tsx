import { fireEvent, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { transcriptionFormWithProvider } from "@/components/settings/capabilities/TranscriptionSettings";
import type { LocalTranscriptionStatusPayload, SettingsPayload } from "@/lib/types";
import {
  installSettingsViewTestHooks,
  jsonResponse,
  renderSettingsView,
  requestMutationMock,
  settingsPayload,
} from "@/tests/settings-test-utils";

const MODELS = [
  { id: "Qwen/Qwen3-ASR-0.6B", label: "Qwen3-ASR 0.6B", download_mb: 1800, memory_mb: 3500, recommended: "cpu" as const },
  { id: "Qwen/Qwen3-ASR-1.7B", label: "Qwen3-ASR 1.7B", download_mb: 4700, memory_mb: 8000, recommended: "gpu" as const },
];

function localPayload(installed: boolean): SettingsPayload {
  return {
    ...settingsPayload(),
    transcription: {
      enabled: true,
      provider: "local",
      provider_configured: installed,
      model: "Qwen/Qwen3-ASR-0.6B",
      language: null,
      max_duration_sec: 120,
      max_upload_mb: 25,
      providers: [
        { name: "groq", label: "Groq", configured: false },
        { name: "local", label: "On this device", configured: installed, local: true },
      ],
      local: { device: "cpu", threads: null, idle_unload_minutes: 10, installed, models: MODELS },
    },
  };
}

function statusPayload(installed: boolean): LocalTranscriptionStatusPayload {
  return {
    runtime: {
      installed,
      installing: false,
      install_error: null,
      install_log: [],
      engine_state: "stopped",
      engine_device: null,
      engine_model: null,
      engine_error: null,
    },
    devices: [
      { id: "cpu", name: "CPU", label: "CPU", kind: "cpu", cores: 16 },
      { id: "cuda:0", name: "NVIDIA RTX A4000", label: "NVIDIA RTX A4000 (#0)", kind: "cuda", memory_mb: 16376 },
      { id: "cuda:1", name: "NVIDIA RTX A4000", label: "NVIDIA RTX A4000 (#1)", kind: "cuda", memory_mb: 16376 },
    ],
    device_source: installed ? "runtime" : "system",
    selected_device: "cpu",
    selected_device_available: true,
    models: MODELS,
  };
}

function stubStatusFetch(installed: boolean) {
  const fetchMock = vi.fn((url: string) => {
    if (url.includes("/api/settings/transcription/local")) {
      return Promise.resolve(jsonResponse(statusPayload(installed)));
    }
    return new Promise<Response>(() => {});
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

describe("Local transcription settings", () => {
  installSettingsViewTestHooks();

  it("lists hardware by name and saves the chosen GPU", async () => {
    stubStatusFetch(true);
    renderSettingsView({ initialSection: "voice", initialSettings: localPayload(true) });

    const hardware = await screen.findByRole("combobox", { name: "Hardware" });
    await screen.findByRole("option", { name: "NVIDIA RTX A4000 (#1) · 16 GB" });
    expect(screen.getByRole("option", { name: "CPU" })).toBeInTheDocument();
    expect(screen.getByText("Installed · idle")).toBeInTheDocument();
    expect(screen.getByText("CPU threads")).toBeInTheDocument();

    fireEvent.change(hardware, { target: { value: "cuda:1" } });
    expect(screen.queryByText("CPU threads")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /save/i }));

    await waitFor(() =>
      expect(requestMutationMock).toHaveBeenCalledWith(
        "settings.transcription.update",
        expect.objectContaining({
          provider: "local",
          model: "Qwen/Qwen3-ASR-0.6B",
          local_device: "cuda:1",
          local_threads: "",
          local_idle_unload_minutes: 10,
        }),
        expect.any(Number),
      ),
    );
  });

  it("installs the engine when it is missing", async () => {
    stubStatusFetch(false);
    requestMutationMock.mockResolvedValue({ runtime: { ...statusPayload(false).runtime, installing: true } });
    renderSettingsView({ initialSection: "voice", initialSettings: localPayload(false) });

    expect(await screen.findByText("Not installed")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Install engine" }));

    await waitFor(() =>
      expect(requestMutationMock).toHaveBeenCalledWith(
        "settings.transcription.local_install",
        {},
        expect.any(Number),
      ),
    );
    expect(await screen.findByText("Installing…")).toBeInTheDocument();
  });

  it("resets the model when switching to or from the local engine", () => {
    const base = {
      enabled: true,
      provider: "groq",
      model: "whisper-large-v3",
      language: "",
      maxDurationSec: 120,
      maxUploadMb: 25,
      correctText: false,
      localDevice: "cpu",
      localThreads: null,
      localIdleUnloadMinutes: 10,
    };
    const local = transcriptionFormWithProvider(base, "local", MODELS.map((model) => model.id));
    expect(local.model).toBe("Qwen/Qwen3-ASR-0.6B");
    expect(transcriptionFormWithProvider(local, "openai").model).toBe("");
    expect(transcriptionFormWithProvider(base, "openai").model).toBe("whisper-large-v3");
  });
});
