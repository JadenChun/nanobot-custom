import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import { ModelRoutingSection } from "@/components/settings/models/ModelRoutingSection";
import { ApiError, type WebUIMutationTransport } from "@/lib/api";
import type { SuperAgentModelRoutingPayload } from "@/lib/projects-types";
import type { SettingsPayload } from "@/lib/types";
import {
  installSettingsViewTestHooks,
  jsonResponse,
  openPopover,
  renderSettingsView,
  requestMutationMock,
  settingsPayload,
} from "@/tests/settings-test-utils";

function makeModelRoutingPayload(
  overrides: Partial<SuperAgentModelRoutingPayload> = {},
): SuperAgentModelRoutingPayload {
  return {
    main_assistant: "default",
    main_assistant_locality: "cloud",
    role_defaults: {
      planning: {
        preset: "deep",
        reasoning_effort: "high",
        description: "Architecture and multi-step planning",
        provider: "anthropic",
        model: "anthropic/claude-opus-4-5",
        locality: "cloud",
      },
      coding: {
        preset: "default",
        reasoning_effort: "medium",
        description: "Implementation and debugging",
        provider: "openai",
        model: "openai/gpt-4o",
        locality: "cloud",
      },
      research: {
        preset: "strata",
        reasoning_effort: null,
        description: "Comparison and document review",
        provider: "lmstudio",
        model: "qwen2.5-32b",
        locality: "local",
      },
      writing: {
        preset: "custom-endpoint",
        reasoning_effort: null,
        description: "Drafting and editing",
        provider: "custom",
        model: "my-model",
        locality: "unknown",
      },
    },
    available_presets: [
      {
        name: "default",
        model: "openai/gpt-4o",
        provider: "openai",
        locality: "cloud",
        supported_reasoning_efforts: ["none", "low", "medium", "high"],
      },
      {
        name: "deep",
        model: "anthropic/claude-opus-4-5",
        provider: "anthropic",
        locality: "cloud",
        supported_reasoning_efforts: ["low", "medium", "high"],
      },
      {
        name: "strata",
        model: "qwen2.5-32b",
        provider: "lmstudio",
        locality: "local",
        supported_reasoning_efforts: [],
      },
      {
        name: "custom-endpoint",
        model: "my-model",
        provider: "custom",
        locality: "unknown",
        supported_reasoning_efforts: [],
      },
    ],
    ...overrides,
  };
}

describe("ModelRoutingSection & Settings -> Model routing", () => {
  afterEach(cleanup);

  it("renders main assistant + all 4 roles with verified Local/Cloud/Unknown badges and future-allocations notice", () => {
    const transport: WebUIMutationTransport = { requestMutation: vi.fn() };
    render(<ModelRoutingSection routing={makeModelRoutingPayload()} transport={transport} />);

    expect(screen.getByTestId("model-routing-section")).toBeInTheDocument();
    expect(screen.getByTestId("model-routing-main-locality")).toHaveTextContent("Cloud");
    expect(screen.getByTestId("model-routing-main-locality")).toHaveAttribute("data-locality", "cloud");

    expect(screen.getByTestId("model-routing-role-locality-planning")).toHaveTextContent("Cloud");
    expect(screen.getByTestId("model-routing-role-locality-coding")).toHaveTextContent("Cloud");
    expect(screen.getByTestId("model-routing-role-locality-research")).toHaveTextContent("Local");
    expect(screen.getByTestId("model-routing-role-locality-writing")).toHaveTextContent("Unknown");

    expect(screen.getByTestId("model-routing-future-note")).toHaveTextContent(
      "Changing role defaults affects future allocations only and leaves existing sessions unchanged.",
    );

    // Narrow mobile >= 44px (min-h-11) touch targets on controls.
    expect(screen.getByTestId("model-routing-main-preset").className).toContain("min-h-11");
    expect(screen.getByTestId("model-routing-role-preset-planning").className).toContain("min-h-11");
    expect(screen.getByTestId("model-routing-save").className).toContain("min-h-11");
  });

  it("uses verified preset locality rather than inferring locality from preset names", () => {
    const routing = makeModelRoutingPayload({
      available_presets: [
        {
          name: "local-named-but-cloud",
          model: "openai/gpt-4o",
          provider: "openai",
          locality: "cloud",
          supported_reasoning_efforts: [],
        },
      ],
      main_assistant: "local-named-but-cloud",
      main_assistant_locality: "cloud",
    });

    render(<ModelRoutingSection routing={routing} transport={{ requestMutation: vi.fn() }} />);
    expect(screen.getByTestId("model-routing-main-locality")).toHaveTextContent("Cloud");
    expect(screen.getByTestId("model-routing-main-locality")).toHaveAttribute("data-locality", "cloud");
  });

  it("edits main_assistant, role defaults, reasoning effort, and description hint and saves via settings.superagent.model_routing.update", async () => {
    const user = userEvent.setup();
    const initial = makeModelRoutingPayload();
    const updated: SuperAgentModelRoutingPayload = {
      ...initial,
      main_assistant: "strata",
      main_assistant_locality: "local",
      role_defaults: {
        ...initial.role_defaults,
        coding: {
          preset: "deep",
          reasoning_effort: "high",
          description: "Critical refactoring",
          provider: "anthropic",
          model: "anthropic/claude-opus-4-5",
          locality: "cloud",
        },
        writing: {
          preset: "strata",
          reasoning_effort: null,
          description: "Drafting and editing",
          provider: "lmstudio",
          model: "qwen2.5-32b",
          locality: "local",
        },
      },
    };
    const requestMutation = vi.fn().mockResolvedValueOnce(updated);
    const onSaved = vi.fn();

    render(
      <ModelRoutingSection
        routing={initial}
        transport={{ requestMutation }}
        onSaved={onSaved}
      />,
    );

    const saveBtn = screen.getByTestId("model-routing-save");
    expect(saveBtn).toBeDisabled();

    // Change main assistant to strata (local).
    await user.click(screen.getByTestId("model-routing-main-preset"));
    await user.click(screen.getByRole("menuitem", { name: /strata/i }));
    expect(screen.getByTestId("model-routing-main-locality")).toHaveTextContent("Local");

    // Change coding preset to deep and reasoning effort to high, plus description hint.
    await user.click(screen.getByTestId("model-routing-role-preset-coding"));
    await user.click(screen.getByRole("menuitem", { name: /deep/i }));

    await user.click(screen.getByTestId("model-routing-role-effort-coding"));
    await user.click(screen.getByRole("menuitem", { name: "High" }));

    const codingDesc = screen.getByLabelText("Description hint for Coding");
    fireEvent.change(codingDesc, { target: { value: "Critical refactoring" } });

    // Change writing preset to strata (no reasoning efforts -> managed by model).
    await user.click(screen.getByTestId("model-routing-role-preset-writing"));
    await user.click(screen.getByRole("menuitem", { name: /strata/i }));
    expect(screen.getByTestId("model-routing-role-effort-writing")).toBeDisabled();
    expect(screen.getByTestId("model-routing-role-effort-writing")).toHaveTextContent("Managed by model");
    expect(screen.getByTestId("model-routing-role-locality-writing")).toHaveTextContent("Local");

    expect(saveBtn).toBeEnabled();
    await user.click(saveBtn);

    await waitFor(() => expect(requestMutation).toHaveBeenCalledTimes(1));
    expect(requestMutation).toHaveBeenCalledWith(
      "settings.superagent.model_routing.update",
      {
        main_assistant: "strata",
        role_defaults: {
          planning: {
            preset: "deep",
            reasoning_effort: "high",
            description: "Architecture and multi-step planning",
          },
          coding: {
            preset: "deep",
            reasoning_effort: "high",
            description: "Critical refactoring",
          },
          research: {
            preset: "strata",
            reasoning_effort: null,
            description: "Comparison and document review",
          },
          writing: {
            preset: "strata",
            reasoning_effort: null,
            description: "Drafting and editing",
          },
        },
      },
      expect.any(Number),
    );
    expect(onSaved).toHaveBeenCalledWith(updated);
    expect(await screen.findByTestId("model-routing-saved")).toHaveTextContent(
      "Model routing saved. Future allocations will use these defaults.",
    );
    expect(saveBtn).toBeDisabled();
  });

  it("displays clean validation errors returned by settings.superagent.model_routing.update", async () => {
    const user = userEvent.setup();
    const requestMutation = vi
      .fn()
      .mockRejectedValueOnce(
        new ApiError(
          400,
          JSON.stringify({
            error: "invalid_reasoning_effort",
            detail: "Effort 'xhigh' is not supported for preset 'deep'.",
          }),
        ),
      );

    render(
      <ModelRoutingSection
        routing={makeModelRoutingPayload()}
        transport={{ requestMutation }}
      />,
    );

    await user.click(screen.getByTestId("model-routing-main-preset"));
    await user.click(screen.getByRole("menuitem", { name: /deep/i }));
    await user.click(screen.getByTestId("model-routing-save"));

    const alert = await screen.findByTestId("model-routing-error");
    expect(alert).toHaveTextContent("Effort 'xhigh' is not supported for preset 'deep'.");
  });
});

describe("SettingsView -> Models -> Model routing tab integration", () => {
  installSettingsViewTestHooks();

  it("renders Model routing in its own tab under Settings -> Models, saves via ClientProvider, and preserves saved state across tab switches", async () => {
    const base = settingsPayload();
    const routing = makeModelRoutingPayload();
    const initial: SettingsPayload = {
      ...base,
      superagent_model_routing: routing,
    };
    const updatedRouting: SuperAgentModelRoutingPayload = {
      ...routing,
      main_assistant: "strata",
      main_assistant_locality: "local",
    };

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url === "/api/settings") return jsonResponse(initial);
        return { ok: false, status: 404, json: async () => ({}) } as Response;
      }),
    );
    requestMutationMock.mockResolvedValueOnce(updatedRouting);

    renderSettingsView({ initialSection: "models", initialSettings: initial, superAgent: true });

    // Default tab is Models & presets; Model routing is not inline there.
    expect(await screen.findByText("Automatic fallback")).toBeInTheDocument();
    expect(screen.queryByTestId("model-routing-section")).not.toBeInTheDocument();

    // Switch to the Model routing tab.
    fireEvent.click(screen.getByRole("button", { name: "Model routing" }));

    const section = await screen.findByTestId("model-routing-section");
    expect(within(section).getByText("Model routing")).toBeInTheDocument();

    const trigger = within(section).getByTestId("model-routing-main-preset");
    await openPopover(trigger);
    fireEvent.click(screen.getByRole("menuitem", { name: /strata/i }));
    fireEvent.click(within(section).getByTestId("model-routing-save"));

    await waitFor(() =>
      expect(requestMutationMock).toHaveBeenCalledWith(
        "settings.superagent.model_routing.update",
        expect.objectContaining({ main_assistant: "strata" }),
        expect.any(Number),
      ),
    );
    expect(await within(section).findByTestId("model-routing-saved")).toBeInTheDocument();

    // Switching away and back preserves the saved routing state.
    fireEvent.click(screen.getByRole("button", { name: "Models & presets" }));
    expect(await screen.findByText("Automatic fallback")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Model routing" }));

    const reopened = await screen.findByTestId("model-routing-section");
    expect(within(reopened).getByTestId("model-routing-main-preset")).toHaveTextContent("strata");
    expect(within(reopened).getByTestId("model-routing-main-locality")).toHaveTextContent("Local");
  });

  it("opens directly to the Model routing tab when initialSection is model_routing", async () => {
    const initial: SettingsPayload = {
      ...settingsPayload(),
      superagent_model_routing: makeModelRoutingPayload(),
    };
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url === "/api/settings") return jsonResponse(initial);
        return { ok: false, status: 404, json: async () => ({}) } as Response;
      }),
    );

    renderSettingsView({
      initialSection: "model_routing",
      initialSettings: initial,
      superAgent: true,
    });

    expect(await screen.findByTestId("model-routing-section")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Model routing" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
  });

  it("hides the Model routing tab when the SuperAgent capability is off, even if routing is present", async () => {
    const initial: SettingsPayload = {
      ...settingsPayload(),
      superagent_model_routing: makeModelRoutingPayload(),
    };
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url === "/api/settings") return jsonResponse(initial);
        return { ok: false, status: 404, json: async () => ({}) } as Response;
      }),
    );

    renderSettingsView({ initialSection: "model_routing", initialSettings: initial });

    // Falls back to Models & presets and hides the Model routing tab.
    expect(await screen.findByText("Automatic fallback")).toBeInTheDocument();
    expect(screen.queryByTestId("model-routing-section")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Model routing" })).not.toBeInTheDocument();
  });
});
