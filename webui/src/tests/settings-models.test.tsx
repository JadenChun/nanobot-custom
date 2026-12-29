import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import type { SettingsPayload } from "@/lib/types";
import { requestMutationMock, jsonResponse, settingsPayload, renderSettingsView, openPopover, installSettingsViewTestHooks } from "@/tests/settings-test-utils";


function settingsPayloadWithBackup(): {
  payload: SettingsPayload;
  backupPreset: SettingsPayload["model_presets"][number];
} {
  const base = settingsPayload();
  const backupPreset = {
    ...base.model_presets[0],
    name: "backup",
    label: "Backup",
    active: false,
    model: "anthropic/claude-sonnet-4",
    provider: "anthropic",
    resolved_provider: "anthropic",
  };
  return {
    backupPreset,
    payload: {
      ...base,
      model_presets: [base.model_presets[0], backupPreset],
      model_call_order: ["primary", "backup"],
      providers: [
        {
          name: "openai",
          label: "OpenAI",
          configured: true,
        },
        {
          name: "anthropic",
          label: "Anthropic",
          configured: true,
        },
      ],
    },
  };
}

function autoDynamicProviderPayload(
  options: {
    configured: boolean;
    hasApiKey: boolean;
    apiBase: string | null;
    apiKeyHint: string | null;
  },
): SettingsPayload {
  const base = settingsPayload();
  return {
    ...base,
    agent: {
      ...base.agent,
      model: "companyProxy/gpt-4o",
      provider: "companyProxy",
      resolved_provider: "companyProxy",
      has_api_key: options.hasApiKey,
    },
    model_presets: [
      {
        ...base.model_presets[0],
        model: "companyProxy/gpt-4o",
        provider: "auto",
        resolved_provider: "companyProxy",
      },
    ],
    providers: [
      {
        name: "companyProxy",
        label: "Company Proxy",
        configured: options.configured,
        auth_type: "api_key",
        api_key_required: false,
        api_key_hint: options.apiKeyHint,
        api_base: options.apiBase,
        default_api_base: null,
      },
    ],
  };
}

async function togglePresetEditor(name = "primary") {
  const row = await screen.findByTestId(`model-call-order-row-${name}`);
  fireEvent.click(within(row).getAllByRole("button")[0]);
}

describe("Settings models", () => {
  installSettingsViewTestHooks();

  it("shows restored Local Inference Manager models without a manual refresh", async () => {
    const payload = settingsPayload();
    payload.providers = [
      { name: "local_manager", label: "Local Inference Manager", configured: true, model_catalog: "local" },
    ];
    const model = "Qwen4-35B-A3B";
    let restored = false;
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      if (String(input) !== "/api/settings/provider-models?provider=local_manager") {
        return new Response(null, { status: 404 });
      }
      return jsonResponse({
        status: "available",
        models: restored ? [{ id: model, label: model }] : [],
        model_count: restored ? 1 : 0,
      });
    }));

    vi.useFakeTimers();
    try {
      await act(async () => {
        renderSettingsView({ initialSection: "models", initialSettings: payload });
      });
      const catalog = within(screen.getByRole("region", { name: "Available models" }));
      expect(catalog.getByText("No models available.")).toBeInTheDocument();
      restored = true;
      await act(async () => { await vi.advanceTimersByTimeAsync(15_000); });
      expect(catalog.getByText(model)).toBeInTheDocument();
      expect(catalog.queryByText("Qwen4 35B A3B")).not.toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });

  it("shows a saved provider preset only while its model is enabled", async () => {
    const { payload } = settingsPayloadWithBackup();
    payload.providers.push({
      name: "local_manager",
      label: "Local Inference Manager",
      configured: true,
      model_catalog: "local",
    });
    const profile = {
      ...payload.model_presets[0],
      name: "profile-32k",
      model: "local-profile-32k",
      provider: "local_manager",
      resolved_provider: "local_manager",
      context_window_tokens: 32768,
      temperature: 0.4,
      active: false,
    };
    const disabled = { ...payload, model_presets: [...payload.model_presets, profile] };
    const enabled = { ...disabled, model_call_order: [...payload.model_call_order, profile.name] };
    const edited = {
      ...enabled,
      model_presets: [...payload.model_presets, { ...profile, temperature: 0.6 }],
    };
    const reordered = { ...edited, model_call_order: ["primary", profile.name, "backup"] };
    requestMutationMock
      .mockResolvedValueOnce(enabled)
      .mockResolvedValueOnce(disabled)
      .mockResolvedValueOnce(enabled)
      .mockResolvedValueOnce(edited)
      .mockResolvedValueOnce(reordered);
    let refreshed = false;
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      if (String(input) === "/api/settings/provider-models?provider=local_manager") {
        const models = [{ id: profile.model, label: "Profile 32K", context_window: 32768 }];
        if (refreshed) models.push({ id: "new-profile", label: "New profile", context_window: 32768 });
        return jsonResponse({
          status: "available",
          models,
          model_count: models.length,
        });
      }
      return { ok: false, status: 404, json: async () => ({}) } as Response;
    }));

    renderSettingsView({ initialSection: "models", initialSettings: disabled });

    const catalog = await screen.findByRole("region", { name: "Available models" });
    const toggle = await within(catalog).findByRole("switch", { name: "Enable Profile 32K" });
    expect(toggle).not.toBeChecked();
    expect(screen.queryByTestId("model-call-order-row-profile-32k")).not.toBeInTheDocument();
    expect(within(catalog).getByText(profile.model)).toBeInTheDocument();
    expect(within(catalog).getByText("32.8K")).toBeInTheDocument();

    fireEvent.click(toggle);
    const presetRow = await screen.findByTestId("model-call-order-row-profile-32k");
    expect(within(presetRow).getByText("Profile 32K")).toBeInTheDocument();
    expect(presetRow).toHaveAttribute("draggable", "true");
    expect(toggle).toBeChecked();
    expect(requestMutationMock).toHaveBeenNthCalledWith(1, "settings.provider_model.toggle", {
      provider: "local_manager",
      model: profile.model,
      enabled: true,
      label: "Profile 32K",
      contextWindowTokens: 32768,
    }, expect.any(Number));

    await togglePresetEditor(profile.name);
    fireEvent.click(screen.getByRole("button", { name: /Advanced options/ }));
    expect(screen.getByLabelText("Temperature")).toHaveValue(0.4);

    fireEvent.click(toggle);
    await waitFor(() => expect(toggle).not.toBeChecked());
    expect(screen.queryByTestId("model-call-order-row-profile-32k")).not.toBeInTheDocument();
    expect(requestMutationMock).toHaveBeenNthCalledWith(2, "settings.provider_model.toggle", {
      provider: "local_manager",
      model: profile.model,
      enabled: false,
      label: "Profile 32K",
      contextWindowTokens: 32768,
    }, expect.any(Number));

    await togglePresetEditor();
    fireEvent.click(toggle);
    const restored = await screen.findByTestId("model-call-order-row-profile-32k");
    expect(toggle).toBeChecked();
    await togglePresetEditor(profile.name);
    fireEvent.click(screen.getByRole("button", { name: /Advanced options/ }));
    const temperature = screen.getByLabelText("Temperature");
    expect(temperature).toHaveValue(0.4);
    fireEvent.change(temperature, { target: { value: "0.6" } });
    const save = screen.getByRole("button", { name: "Save" });
    fireEvent.click(save);
    await waitFor(() => expect(save).toBeDisabled());
    expect(temperature).toHaveValue(0.6);

    fireEvent.keyDown(restored, { key: "ArrowUp" });
    await waitFor(() => expect(
      screen.getAllByTestId(/^model-call-order-row-/).map((row) => row.dataset.testid),
    ).toEqual([
      "model-call-order-row-primary",
      "model-call-order-row-profile-32k",
      "model-call-order-row-backup",
    ]));

    refreshed = true;
    fireEvent.click(within(catalog).getByRole("button", { name: "Refresh" }));
    expect(await within(catalog).findByRole("switch", { name: "Enable New profile" })).toBeInTheDocument();
  });

  it("shows readable model names without changing IDs and lets each provider collapse", async () => {
    const { payload } = settingsPayloadWithBackup();
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (!url.startsWith("/api/settings/provider-models?")) {
        return { ok: false, status: 404, json: async () => ({}) } as Response;
      }
      const models = url.endsWith("provider=openai")
        ? [{ id: "gpt-4o", label: "gpt-4o" }]
        : [{ id: "anthropic/claude-sonnet-4-6", label: null }];
      return jsonResponse({ status: "available", models, model_count: models.length });
    }));

    renderSettingsView({ initialSection: "models", initialSettings: payload });

    const catalog = within(await screen.findByRole("region", { name: "Available models" }));
    expect(await catalog.findByRole("switch", { name: "Enable Claude Sonnet 4.6" })).toBeInTheDocument();
    expect(catalog.getByText("anthropic/claude-sonnet-4-6")).toBeInTheDocument();
    const anthropic = catalog.getByRole("button", { name: "Anthropic 1" });
    expect(anthropic).toHaveAttribute("aria-expanded", "true");
    fireEvent.click(anthropic);
    expect(anthropic).toHaveAttribute("aria-expanded", "false");
    expect(catalog.queryByRole("switch", { name: "Enable Claude Sonnet 4.6" })).not.toBeInTheDocument();
    expect(catalog.getByRole("switch", { name: "Enable GPT-4o" })).toBeInTheDocument();

    const search = catalog.getByRole("searchbox", { name: "Search available models" });
    fireEvent.change(search, { target: { value: "claude sonnet" } });
    expect(catalog.getByRole("switch", { name: "Enable Claude Sonnet 4.6" })).toBeInTheDocument();
    fireEvent.change(search, { target: { value: "" } });
    expect(anthropic).toHaveAttribute("aria-expanded", "false");
    fireEvent.click(anthropic);
    const toggle = catalog.getByRole("switch", { name: "Enable Claude Sonnet 4.6" });
    requestMutationMock.mockResolvedValueOnce(payload);
    fireEvent.click(toggle);
    await waitFor(() => expect(requestMutationMock).toHaveBeenCalledWith(
      "settings.provider_model.toggle",
      { provider: "anthropic", model: "anthropic/claude-sonnet-4-6", enabled: true, label: "Claude Sonnet 4.6" },
      expect.any(Number),
    ));
  });

  it("searches across providers and loads a deferred catalog when the search has two characters", async () => {
    const payload = settingsPayload();
    payload.providers = [
      { name: "local_manager", label: "Local Inference Manager", configured: true, model_catalog: "local" },
      { name: "orcarouter", label: "OrcaRouter", configured: true, model_catalog: "catalog" },
      { name: "openai_codex", label: "OpenAI Codex", configured: false, auth_type: "oauth", model_catalog: "hybrid" },
      { name: "github_copilot", label: "GitHub Copilot", configured: true, auth_type: "oauth" },
    ];
    const gatewayPath = "/api/settings/provider-models?provider=orcarouter";
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url === gatewayPath) {
        return jsonResponse({
          status: "available",
          models: [{ id: "vendor/remote", label: "Gateway Model", owned_by: "Northwind" }],
          model_count: 1,
        });
      }
      if (url === "/api/settings/provider-models?provider=local_manager") {
        return jsonResponse({
          status: "available",
          models: [{ id: "local-model", label: "Local Model", description: "Northwind profile" }],
          model_count: 1,
        });
      }
      return { ok: false, status: 404, json: async () => ({}) } as Response;
    });
    vi.stubGlobal("fetch", fetchMock);

    renderSettingsView({ initialSection: "models", initialSettings: payload });

    const catalog = within(await screen.findByRole("region", { name: "Available models" }));
    expect(await catalog.findByRole("switch", { name: "Enable Local Model" })).toBeInTheDocument();
    expect(catalog.getByRole("button", { name: "Load models" })).toBeInTheDocument();
    const search = catalog.getByRole("searchbox", { name: "Search available models" });
    fireEvent.change(search, { target: { value: "n" } });
    expect(fetchMock.mock.calls.some(([input]) => String(input) === gatewayPath)).toBe(false);

    fireEvent.change(search, { target: { value: "northwind" } });
    expect(await catalog.findByRole("switch", { name: "Enable Gateway Model" })).toBeInTheDocument();
    expect(catalog.getByRole("switch", { name: "Enable Local Model" })).toBeInTheDocument();
    fireEvent.change(search, { target: { value: "orcarouter" } });
    expect(catalog.queryByRole("switch", { name: "Enable Local Model" })).not.toBeInTheDocument();
    expect(catalog.getByRole("switch", { name: "Enable Gateway Model" })).toBeInTheDocument();
    expect(fetchMock.mock.calls.map(([input]) => String(input)).filter((url) => url.startsWith("/api/settings/provider-models"))).toEqual([
      "/api/settings/provider-models?provider=local_manager",
      gatewayPath,
    ]);
  });

  it("uses the preset name as the canonical identity", async () => {
    const payload = settingsPayload();
    payload.model_presets[0] = {
      ...payload.model_presets[0],
      name: "openai",
      label: "minimax",
    };
    payload.model_call_order = ["openai"];
    payload.agent.model_preset = "openai";
    vi.stubGlobal("fetch", vi.fn(() => new Promise<Response>(() => {})));

    renderSettingsView({ initialSection: "models", initialSettings: payload });

    await togglePresetEditor("openai");

    const editor = screen.getByTestId("model-preset-editor");
    fireEvent.click(within(editor).getByRole("button", { name: /Advanced options/ }));
    expect(within(editor).getByText("Preset name")).toBeInTheDocument();
    expect(within(editor).getByRole("textbox", { name: "Preset name" })).toHaveValue(
      "openai",
    );
    expect(within(editor).queryByText("minimax")).not.toBeInTheDocument();
  });

  it("edits a legacy case-conflicting preset without treating its own name as a rename", async () => {
    const payload = settingsPayload();
    const primary = {
      ...payload.model_presets[0],
      name: "Fast",
      label: "Fast",
      active: true,
    };
    const legacyConflict = {
      ...primary,
      name: "fast",
      label: "fast",
      active: false,
    };
    const legacyPayload: SettingsPayload = {
      ...payload,
      agent: { ...payload.agent, model_preset: "Fast" },
      model_presets: [primary, legacyConflict],
      model_call_order: ["Fast", "fast"],
    };
    vi.stubGlobal("fetch", vi.fn(() => new Promise<Response>(() => {})));
    requestMutationMock.mockResolvedValueOnce(legacyPayload);

    renderSettingsView({ initialSection: "models", initialSettings: legacyPayload });
    await togglePresetEditor("Fast");
    fireEvent.click(screen.getByRole("button", { name: /Advanced options/ }));
    fireEvent.change(screen.getByLabelText("Temperature"), {
      target: { value: "0.4" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));

    await waitFor(() => {
      expect(requestMutationMock).toHaveBeenCalledWith(
        "settings.model_configuration.update",
        { name: "Fast", temperature: 0.4 },
        20_000,
      );
    });
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("renames an existing preset without losing the editor selection", async () => {
    const payload = settingsPayload();
    const renamedPayload: SettingsPayload = {
      ...payload,
      agent: { ...payload.agent, model_preset: "Codex" },
      model_presets: payload.model_presets.map((preset) => ({
        ...preset,
        name: "Codex",
        label: "Codex",
      })),
      model_call_order: ["Codex"],
    };
    vi.stubGlobal("fetch", vi.fn(() => new Promise<Response>(() => {})));
    requestMutationMock.mockResolvedValueOnce(renamedPayload);

    renderSettingsView({ initialSection: "models", initialSettings: payload });
    await togglePresetEditor();
    fireEvent.click(screen.getByRole("button", { name: /Advanced options/ }));

    const nameInput = screen.getByRole("textbox", { name: "Preset name" });
    fireEvent.change(nameInput, { target: { value: "Codex" } });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));

    await waitFor(() => {
      expect(requestMutationMock).toHaveBeenCalledWith(
        "settings.model_configuration.update",
        { name: "primary", new_name: "Codex" },
        20_000,
      );
    });
    expect(await screen.findByTestId("model-call-order-row-Codex")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Advanced options/ }));
    expect(screen.getByRole("textbox", { name: "Preset name" })).toHaveValue("Codex");
  });

  it("maps a server-side name conflict back to the preset name field", async () => {
    const payload = settingsPayload();
    vi.stubGlobal("fetch", vi.fn(() => new Promise<Response>(() => {})));
    requestMutationMock.mockRejectedValueOnce({ status: 409 });

    renderSettingsView({ initialSection: "models", initialSettings: payload });
    await togglePresetEditor();
    fireEvent.click(screen.getByRole("button", { name: /Advanced options/ }));

    const nameInput = screen.getByRole("textbox", { name: "Preset name" });
    fireEvent.change(nameInput, { target: { value: "Codex" } });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "A preset with this name already exists.",
    );
    expect(nameInput).toHaveAttribute("aria-invalid", "true");
  });

  it("keeps generation parameters collapsed and omits provider, model, and context window controls", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url === "/api/settings") return jsonResponse(settingsPayload());
        if (url === "/api/settings/cli-apps") {
          return jsonResponse({ apps: [], installed_count: 0 });
        }
        if (url === "/api/settings/mcp-presets") {
          return jsonResponse({ presets: [], installed_count: 0 });
        }
        return { ok: false, status: 404, json: async () => ({}) } as Response;
      }),
    );

    renderSettingsView({ initialSection: "models" });

    expect(screen.queryByRole("button", { name: "New model preset" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Advanced options/ })).not.toBeInTheDocument();
    await togglePresetEditor();

    const editor = screen.getByTestId("model-preset-editor");
    expect(within(editor).getByText("Default reasoning effort")).toBeInTheDocument();
    expect(within(editor).queryByText("Provider")).not.toBeInTheDocument();
    expect(within(editor).queryByText("Context window")).not.toBeInTheDocument();

    const advanced = await screen.findByRole("button", { name: /Advanced options/ });
    expect(screen.queryByText("Temperature")).not.toBeInTheDocument();

    fireEvent.click(advanced);

    expect(await screen.findByText("Temperature")).toBeInTheDocument();
    expect(screen.getByLabelText("Max output tokens")).toBeInTheDocument();
    expect(screen.queryByText("Context window")).not.toBeInTheDocument();
  });

  it("displays a dynamic default reasoning effort dropdown for the model's supported levels and saves selection", async () => {
    const payload = settingsPayload();
    payload.model_presets[0].model = "claude-opus-4-7";
    payload.model_presets[0].default_reasoning_effort = "high";
    payload.model_presets[0].effective_reasoning_effort = "low";
    payload.model_presets[0].reasoning_effort_values = [
      "",
      "low",
      "medium",
      "high",
      "xhigh",
      "max",
    ];
    const updatedPayload: SettingsPayload = {
      ...payload,
      model_presets: [
        {
          ...payload.model_presets[0],
          reasoning_effort: "xhigh",
          effective_reasoning_effort: "xhigh",
        },
      ],
    };

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url === "/api/settings") return jsonResponse(payload);
        if (url === "/api/settings/cli-apps") {
          return jsonResponse({ apps: [], installed_count: 0 });
        }
        if (url === "/api/settings/mcp-presets") {
          return jsonResponse({ presets: [], installed_count: 0 });
        }
        return { ok: false, status: 404, json: async () => ({}) } as Response;
      }),
    );
    requestMutationMock.mockResolvedValueOnce(updatedPayload);

    renderSettingsView({ initialSection: "models" });

    await togglePresetEditor();

    const dropdown = await screen.findByTestId("reasoning-effort-dropdown");
    expect(dropdown).toHaveTextContent("Low");

    await openPopover(dropdown);
    const items = await screen.findAllByRole("menuitem");
    expect(items.map((item) => item.textContent)).toEqual([
      "Low",
      "Medium",
      "High",
      "Extra high",
      "Max",
    ]);

    fireEvent.click(screen.getByRole("menuitem", { name: "Extra high" }));
    expect(dropdown).toHaveTextContent("Extra high");

    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => {
      expect(requestMutationMock).toHaveBeenCalledWith(
        "settings.model_configuration.update",
        { name: "primary", reasoning_effort: "xhigh" },
        20_000,
      );
    });
    expect(await screen.findByTestId("model-call-order-row-primary")).toHaveTextContent(
      "Extra high",
    );
  });

  it("disables the reasoning effort dropdown when a model manages reasoning automatically", async () => {
    const payload = settingsPayload();
    payload.model_presets[0].model = "magistral-medium-latest";
    payload.model_presets[0].reasoning_effort_values = [""];
    vi.stubGlobal("fetch", vi.fn(() => new Promise<Response>(() => {})));

    renderSettingsView({ initialSection: "models", initialSettings: payload });

    await togglePresetEditor();
    const dropdown = await screen.findByTestId("reasoning-effort-dropdown");
    expect(dropdown).toBeDisabled();
    expect(dropdown).toHaveTextContent("Managed by model");
  });

  it("expands the model preset editor directly below the selected row", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url === "/api/settings") return jsonResponse(settingsPayload());
        if (url === "/api/settings/cli-apps") {
          return jsonResponse({ apps: [], installed_count: 0 });
        }
        if (url === "/api/settings/mcp-presets") {
          return jsonResponse({ presets: [], installed_count: 0 });
        }
        return { ok: false, status: 404, json: async () => ({}) } as Response;
      }),
    );

    renderSettingsView({ initialSection: "models" });

    const row = await screen.findByTestId("model-call-order-row-primary");
    const trigger = within(row).getAllByRole("button")[0];
    expect(screen.queryByTestId("model-preset-editor")).not.toBeInTheDocument();
    expect(trigger).toHaveAttribute("aria-expanded", "false");

    fireEvent.click(trigger);

    const editor = screen.getByTestId("model-preset-editor");
    expect(trigger).toHaveAttribute("aria-pressed", "true");
    expect(trigger).toHaveAttribute("aria-expanded", "true");
    expect(trigger).toHaveAttribute("aria-controls", "model-preset-editor");
    expect(row.parentElement).toHaveAttribute("role", "listitem");
    expect(row.parentElement?.parentElement).toHaveAttribute("role", "list");
    expect(row.nextElementSibling).toBe(editor);
    expect(editor).toHaveClass(
      "slide-in-from-top-1",
      "lg:max-w-6xl",
      "rounded-floating",
    );
    expect(within(editor).getByTestId("reasoning-effort-dropdown")).toBeInTheDocument();

    fireEvent.click(trigger);

    expect(trigger).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByTestId("model-preset-editor")).not.toBeInTheDocument();
  });

  it("drags model presets to reorder and saves the model call order immediately", async () => {
    const { payload, backupPreset } = settingsPayloadWithBackup();
    const updatedPayload: SettingsPayload = {
      ...payload,
      agent: {
        ...payload.agent,
        model: backupPreset.model,
        provider: backupPreset.provider,
        resolved_provider: backupPreset.resolved_provider,
        model_preset: backupPreset.name,
      },
      model_presets: payload.model_presets.map((preset) => ({
        ...preset,
        active: preset.name === backupPreset.name,
      })),
      model_call_order: ["backup", "primary"],
    };
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url === "/api/settings") return jsonResponse(payload);
      if (url === "/api/settings/cli-apps") {
        return jsonResponse({ apps: [], installed_count: 0 });
      }
      if (url === "/api/settings/mcp-presets") {
        return jsonResponse({ presets: [], installed_count: 0 });
      }
      return { ok: false, status: 404, json: async () => ({}) } as Response;
    });
    vi.stubGlobal("fetch", fetchMock);
    requestMutationMock.mockResolvedValueOnce(updatedPayload);

    renderSettingsView({ initialSection: "models", initialSettings: payload });

    await waitFor(() =>
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/settings",
        expect.objectContaining({
          headers: { Authorization: "Bearer tok" },
        }),
      ),
    );
    await togglePresetEditor();
    fireEvent.click(screen.getByRole("button", { name: /Advanced options/ }));
    fireEvent.change(screen.getByLabelText("Temperature"), {
      target: { value: "0.4" },
    });
    const primaryRow = screen.getByTestId("model-call-order-row-primary");
    const backupRow = screen.getByTestId("model-call-order-row-backup");
    expect(backupRow).toHaveAttribute("draggable", "true");
    expect(screen.queryByRole("button", { name: "Move up" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Move down" })).not.toBeInTheDocument();
    const dataTransfer = {
      dropEffect: "move",
      effectAllowed: "move",
      setData: vi.fn(),
    };
    fireEvent.dragStart(backupRow, { dataTransfer });
    fireEvent.dragEnter(primaryRow, { dataTransfer });
    fireEvent.drop(primaryRow, { dataTransfer });

    await waitFor(() => {
      expect(requestMutationMock).toHaveBeenCalledWith(
        "settings.model_call_order.update",
        { order: ["backup", "primary"] },
        20_000,
      );
    });

    expect(screen.queryByRole("button", { name: "Save order" })).not.toBeInTheDocument();
    expect(screen.getByLabelText("Temperature")).toHaveValue(0.4);
    expect(screen.getByRole("button", { name: "Save" })).toBeEnabled();
  });

  it("keeps repeated fallback preset rows stable when changing the primary preset", async () => {
    const { payload, backupPreset } = settingsPayloadWithBackup();
    const initialPayload: SettingsPayload = {
      ...payload,
      agent: {
        ...payload.agent,
        model: backupPreset.model,
        provider: backupPreset.provider,
        resolved_provider: backupPreset.resolved_provider,
        model_preset: backupPreset.name,
      },
      model_presets: payload.model_presets.map((preset) => ({
        ...preset,
        active: preset.name === backupPreset.name,
      })),
      model_call_order: ["backup", "primary", "backup"],
    };
    const updatedPayload: SettingsPayload = {
      ...initialPayload,
      agent: {
        ...payload.agent,
        model_preset: "primary",
      },
      model_presets: payload.model_presets.map((preset) => ({
        ...preset,
        active: preset.name === "primary",
      })),
      model_call_order: ["primary", "backup", "backup"],
    };
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url === "/api/settings") return jsonResponse(initialPayload);
      if (url === "/api/settings/cli-apps") {
        return jsonResponse({ apps: [], installed_count: 0 });
      }
      if (url === "/api/settings/mcp-presets") {
        return jsonResponse({ presets: [], installed_count: 0 });
      }
      return { ok: false, status: 404, json: async () => ({}) } as Response;
    });
    vi.stubGlobal("fetch", fetchMock);
    requestMutationMock.mockResolvedValueOnce(updatedPayload);

    renderSettingsView({ initialSection: "models", initialSettings: initialPayload });

    const primaryRow = screen.getByTestId("model-call-order-row-primary");
    const backupRows = screen.getAllByTestId("model-call-order-row-backup");
    const firstBackupRow = backupRows[0];
    const secondBackupRow = backupRows[1];
    const secondBackupTrigger = within(secondBackupRow).getAllByRole("button")[0];
    fireEvent.click(secondBackupTrigger);
    expect(screen.getAllByTestId("model-preset-editor")).toHaveLength(1);
    expect(secondBackupRow.nextElementSibling).toBe(
      screen.getByTestId("model-preset-editor"),
    );
    fireEvent.click(secondBackupTrigger);

    const dataTransfer = {
      dropEffect: "move",
      effectAllowed: "move",
      setData: vi.fn(),
    };
    fireEvent.dragStart(primaryRow, { dataTransfer });
    fireEvent.dragEnter(firstBackupRow, { dataTransfer });
    fireEvent.drop(firstBackupRow, { dataTransfer });

    await waitFor(() =>
      expect(
        screen
          .getAllByTestId(/^model-call-order-row-/)
          .map((row) => row.getAttribute("data-testid")),
      ).toEqual([
        "model-call-order-row-primary",
        "model-call-order-row-backup",
        "model-call-order-row-backup",
      ]),
    );
  });

  it("restores the model call order when immediate persistence fails", async () => {
    const { payload } = settingsPayloadWithBackup();
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url === "/api/settings") return jsonResponse(payload);
      if (url === "/api/settings/cli-apps") {
        return jsonResponse({ apps: [], installed_count: 0 });
      }
      if (url === "/api/settings/mcp-presets") {
        return jsonResponse({ presets: [], installed_count: 0 });
      }
      return { ok: false, status: 404, json: async () => ({}) } as Response;
    });
    vi.stubGlobal("fetch", fetchMock);
    requestMutationMock.mockRejectedValueOnce(new Error("Order update failed"));

    renderSettingsView({ initialSection: "models", initialSettings: payload });

    await waitFor(() =>
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/settings",
        expect.objectContaining({
          headers: { Authorization: "Bearer tok" },
        }),
      ),
    );
    fireEvent.keyDown(screen.getByTestId("model-call-order-row-backup"), {
      key: "ArrowUp",
    });

    expect(await screen.findByText("Order update failed")).toBeInTheDocument();
    expect(
      screen
        .getAllByTestId(/^model-call-order-row-/)
        .map((row) => row.getAttribute("data-testid")),
    ).toEqual([
      "model-call-order-row-primary",
      "model-call-order-row-backup",
    ]);
  });

  it("converts legacy model settings into presets before editing call order", async () => {
    const migratedPayload = settingsPayload();
    const defaultPreset = {
      ...migratedPayload.model_presets[0],
      name: "default",
      label: "Default",
      is_default: true,
    };
    const legacyPayload: SettingsPayload = {
      ...migratedPayload,
      agent: {
        ...migratedPayload.agent,
        model_preset: "default",
      },
      model_presets: [defaultPreset],
      model_call_order: [],
      model_call_order_editable: false,
      model_configuration_migratable: true,
    };
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url === "/api/settings") return jsonResponse(legacyPayload);
      if (url === "/api/settings/cli-apps") {
        return jsonResponse({ apps: [], installed_count: 0 });
      }
      if (url === "/api/settings/mcp-presets") {
        return jsonResponse({ presets: [], installed_count: 0 });
      }
      return { ok: false, status: 404, json: async () => ({}) } as Response;
    });
    vi.stubGlobal("fetch", fetchMock);
    requestMutationMock.mockResolvedValueOnce(migratedPayload);

    renderSettingsView({ initialSection: "models", initialSettings: legacyPayload });

    fireEvent.click(
      await screen.findByRole("button", { name: "Convert to presets" }),
    );

    await waitFor(() =>
      expect(requestMutationMock).toHaveBeenCalledWith(
        "settings.model_configuration.migrate",
        {},
        20_000,
      ),
    );
    expect(
      screen.queryByRole("button", { name: "Convert to presets" }),
    ).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Save order" })).not.toBeInTheDocument();
    expect(screen.queryByText("Default")).not.toBeInTheDocument();
  });

  it("starts fresh users with an empty preset list instead of legacy conversion", async () => {
    const base = settingsPayload();
    const freshPayload: SettingsPayload = {
      ...base,
      agent: {
        ...base.agent,
        model: "anthropic/claude-opus-4-5",
        provider: "auto",
        resolved_provider: null,
        has_api_key: false,
        model_preset: "default",
      },
      model_presets: [
        {
          ...base.model_presets[0],
          name: "default",
          label: "Default",
          active: true,
          is_default: true,
          model: "anthropic/claude-opus-4-5",
          provider: "auto",
          resolved_provider: null,
        },
      ],
      model_call_order: [],
      model_call_order_editable: false,
      model_configuration_migratable: false,
      providers: [],
    };
    vi.stubGlobal("fetch", vi.fn(() => new Promise<Response>(() => {})));

    renderSettingsView({ initialSection: "models", initialSettings: freshPayload });

    fireEvent.click(await screen.findByRole("button", { name: "Models & presets" }));
    expect(await screen.findByText("No models enabled yet")).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: "New model preset" }),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: "Convert to presets" }),
    ).not.toBeInTheDocument();
    expect(screen.queryByText("claude-opus-4-5")).not.toBeInTheDocument();
  });

  it("does not expose the synthetic default configuration as a WebUI preset", async () => {
    const base = settingsPayload();
    const payload: SettingsPayload = {
      ...base,
      agent: {
        ...base.agent,
        model: "MiniMax-M3",
        provider: "minimax_anthropic",
        resolved_provider: "minimax_anthropic",
        model_preset: "fast",
      },
      model_presets: [
        {
          ...base.model_presets[0],
          name: "default",
          label: "Default",
          active: false,
          is_default: true,
          model: "openai-codex/gpt-5.5",
          provider: "openai_codex",
          resolved_provider: "openai_codex",
        },
        {
          ...base.model_presets[0],
          name: "fast",
          label: "fast",
          active: true,
          is_default: false,
          model: "MiniMax-M3",
          provider: "minimax_anthropic",
          resolved_provider: "minimax_anthropic",
        },
      ],
      model_call_order: ["fast"],
      providers: [
        {
          name: "openai_codex",
          label: "OpenAI Codex",
          configured: true,
          auth_type: "oauth",
          api_key_required: false,
          api_key_hint: null,
          api_base: null,
          default_api_base: null,
          oauth_account: "acct-test",
          oauth_expires_at: null,
          oauth_login_supported: true,
        },
        {
          name: "minimax_anthropic",
          label: "MiniMax (Anthropic)",
          configured: true,
          auth_type: "api_key",
          api_key_required: true,
          api_key_hint: "sk-...",
          api_base: "https://api.minimax.io/anthropic",
          default_api_base: "https://api.minimax.io/anthropic",
        },
      ],
    };
    vi.stubGlobal("fetch", vi.fn(() => new Promise<Response>(() => {})));

    renderSettingsView({ initialSection: "models", initialSettings: payload });

    expect((await screen.findAllByText("MiniMax-M3")).length).toBeGreaterThan(0);
    expect(screen.getAllByText("fast").length).toBeGreaterThan(0);
    expect(screen.queryByText("Default")).not.toBeInTheDocument();
    expect(screen.queryByText("openai-codex/gpt-5.5")).not.toBeInTheDocument();
  });

  it("does not expose the synthetic default preset in the overview summary", async () => {
    const base = settingsPayload();
    const payload: SettingsPayload = {
      ...base,
      agent: {
        ...base.agent,
        model_preset: "default",
      },
      model_presets: [
        {
          ...base.model_presets[0],
          name: "default",
          label: "Default",
          is_default: true,
        },
      ],
      model_call_order: [],
      model_call_order_editable: false,
    };
    vi.stubGlobal("fetch", vi.fn(() => new Promise<Response>(() => {})));

    renderSettingsView({ initialSection: "overview", initialSettings: payload });

    expect(await screen.findByText("openai/gpt-4o")).toBeInTheDocument();
    expect(screen.queryByText("openai · default")).not.toBeInTheDocument();
    expect(screen.getByText("openai")).toBeInTheDocument();
  });

  it("uses the resolved provider row for auto dynamic providers without api keys", async () => {
    vi.stubGlobal("fetch", vi.fn(() => new Promise<Response>(() => {})));

    renderSettingsView({
      initialSection: "models",
      initialSettings: autoDynamicProviderPayload({
        configured: true,
        hasApiKey: false,
        apiBase: "https://proxy.example.test/v1",
        apiKeyHint: null,
      }),
    });

    expect((await screen.findAllByText("companyProxy/gpt-4o")).length).toBeGreaterThan(0);
    expect(screen.getAllByText("Company Proxy").length).toBeGreaterThan(0);
    expect(screen.queryByText("Provider setup required")).not.toBeInTheDocument();
  });

  it("does not treat auto dynamic provider api keys as configured without apiBase", async () => {
    vi.stubGlobal("fetch", vi.fn(() => new Promise<Response>(() => {})));

    renderSettingsView({
      initialSection: "models",
      initialSettings: autoDynamicProviderPayload({
        configured: false,
        hasApiKey: true,
        apiBase: null,
        apiKeyHint: "sk-...",
      }),
    });

    expect((await screen.findAllByText("companyProxy/gpt-4o")).length).toBeGreaterThan(0);
    expect(screen.getByText("Provider setup required")).toBeInTheDocument();
    expect(
      screen.queryByText("Configure this provider before saving the preset."),
    ).not.toBeInTheDocument();
  });

  it("marks the current model as unconfigured when its provider needs setup", async () => {
    const payload: SettingsPayload = {
      ...settingsPayload(),
      agent: {
        ...settingsPayload().agent,
        model: "openai-codex/gpt-5.1-codex",
        provider: "openai_codex",
        resolved_provider: "openai_codex",
        has_api_key: false,
      },
      model_presets: [
        {
          ...settingsPayload().model_presets[0],
          model: "openai-codex/gpt-5.1-codex",
          provider: "openai_codex",
        },
      ],
      providers: [
        {
          name: "openai_codex",
          label: "OpenAI Codex",
          configured: false,
          auth_type: "oauth",
          api_key_required: false,
          api_key_hint: null,
          api_base: null,
          default_api_base: null,
          oauth_account: null,
          oauth_expires_at: null,
          oauth_login_supported: true,
        },
      ],
    };
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url === "/api/settings") return jsonResponse(payload);
        if (url === "/api/settings/cli-apps") {
          return jsonResponse({ apps: [], installed_count: 0 });
        }
        if (url === "/api/settings/mcp-presets") {
          return jsonResponse({ presets: [], installed_count: 0 });
        }
        return { ok: false, status: 404, json: async () => ({}) } as Response;
      }),
    );

    renderSettingsView({ initialSection: "models" });

    expect(await screen.findByText("Provider setup required")).toBeInTheDocument();
    await togglePresetEditor();
    expect(screen.getAllByText(/Sign in before saving/).length).toBeGreaterThan(0);
    expect(await screen.findByRole("button", { name: "Sign in" })).toBeInTheDocument();
  });

  it("renders the automatic fallback switch off by default and toggles it via settings.agent.update", async () => {
    const { payload } = settingsPayloadWithBackup();
    const initialPayload: SettingsPayload = {
      ...payload,
      agent: {
        ...payload.agent,
        auto_fallback: false,
      },
    };
    const enabledPayload: SettingsPayload = {
      ...initialPayload,
      agent: {
        ...initialPayload.agent,
        auto_fallback: true,
      },
    };
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url === "/api/settings") return jsonResponse(initialPayload);
        if (url === "/api/settings/cli-apps") {
          return jsonResponse({ apps: [], installed_count: 0 });
        }
        if (url === "/api/settings/mcp-presets") {
          return jsonResponse({ presets: [], installed_count: 0 });
        }
        return { ok: false, status: 404, json: async () => ({}) } as Response;
      }),
    );
    requestMutationMock
      .mockResolvedValueOnce(enabledPayload)
      .mockResolvedValueOnce(initialPayload);

    renderSettingsView({ initialSection: "models" });

    const toggle = await screen.findByRole("switch", { name: "Automatic fallback" });
    expect(toggle).toHaveAttribute("aria-checked", "false");
    expect(
      screen.getByText(/Drag to reorder enabled models/),
    ).toBeInTheDocument();

    fireEvent.click(toggle);

    await waitFor(() => {
      expect(requestMutationMock).toHaveBeenNthCalledWith(
        1,
        "settings.agent.update",
        { auto_fallback: true },
        20_000,
      );
      expect(toggle).toHaveAttribute("aria-checked", "true");
    });
    expect(
      screen.getByText(/Drag to set fallback order/),
    ).toBeInTheDocument();

    fireEvent.click(toggle);

    await waitFor(() => {
      expect(requestMutationMock).toHaveBeenNthCalledWith(
        2,
        "settings.agent.update",
        { auto_fallback: false },
        20_000,
      );
      expect(toggle).toHaveAttribute("aria-checked", "false");
    });
  });

});
