import { fireEvent, screen, within } from "@testing-library/react";
import { expect, it } from "vitest";
import {
  installSettingsViewTestHooks,
  renderSettingsView,
  requestMutationMock,
  settingsPayload,
} from "@/tests/settings-test-utils";

installSettingsViewTestHooks();

async function chooseProviderToConfigure(label: string) {
  fireEvent.pointerDown(
    await screen.findByRole("button", { name: "Add your own model provider" }),
  );
  fireEvent.click(await screen.findByRole("menuitem", { name: label }));
}

it("shows Antigravity install guidance in Settings -> Models when agy CLI is missing", async () => {
  const payload = settingsPayload();
  payload.providers = [
    {
      name: "antigravity",
      label: "Google Antigravity",
      configured: false,
      auth_type: "oauth",
      oauth_login_supported: false,
      oauth_detail: "Install Antigravity CLI: curl -fsSL https://antigravity.google/cli/install.sh | bash",
      model_catalog: "hybrid",
    },
  ];

  renderSettingsView({ initialSection: "models", initialSettings: payload });
  await chooseProviderToConfigure("Google Antigravity");

  expect(
    await screen.findByText(/Install Antigravity CLI: curl -fsSL https:\/\/antigravity\.google\/cli\/install\.sh \| bash/),
  ).toBeInTheDocument();
  const signInBtn = screen.getByRole("button", { name: "Sign in" });
  expect(signInBtn).toBeDisabled();
});

it("renders poll-only OAuth dialog without code input when Antigravity starts local browser sign-in", async () => {
  const payload = settingsPayload();
  payload.providers = [
    {
      name: "antigravity",
      label: "Google Antigravity",
      configured: false,
      auth_type: "oauth",
      oauth_login_supported: true,
      model_catalog: "hybrid",
    },
  ];
  requestMutationMock.mockImplementation(async (action: string) => {
    if (action === "settings.provider.oauth_login") {
      return {
        status: "authorization_required",
        provider: "antigravity",
        flow_id: "flow-agy-1",
        authorization_url: "",
        expires_in: 300,
        completion_input: "poll",
      };
    }
    return { status: "pending", provider: "antigravity", flow_id: "flow-agy-1" };
  });

  renderSettingsView({ initialSection: "models", initialSettings: payload });
  await chooseProviderToConfigure("Google Antigravity");
  fireEvent.click(await screen.findByRole("button", { name: "Sign in" }));

  const dialog = await screen.findByRole("dialog");
  expect(within(dialog).getByText(/Complete sign-in in your browser window/i)).toBeInTheDocument();
  expect(within(dialog).queryByRole("textbox")).toBeNull();
});
