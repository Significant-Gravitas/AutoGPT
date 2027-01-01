import { render, screen } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { useForm } from "react-hook-form";
import { afterEach, describe, expect, it, vi } from "vitest";

import { getV1InitiateOauthFlow } from "@/app/api/__generated__/endpoints/integrations/integrations";
import type { ApiKeyConnectFormValues } from "../../DetailView/schema";
import { useOAuthConnect } from "../../DetailView/useOAuthConnect";
import { AuthType } from "../../../helpers";
import { WorkflowConnectionView } from "../WorkflowConnectionView";

vi.mock("@/lib/oauth-popup", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/oauth-popup")>()),
  preOpenOAuthPopup: vi.fn(() => null),
  openOAuthPopup: vi.fn(() => ({
    promise: Promise.reject(new Error("The sign-in window was closed")),
    cleanup: { abort: vi.fn() },
    popupBlocked: false,
    fallbackBlocked: false,
  })),
}));

vi.mock("@/app/api/__generated__/endpoints/integrations/integrations", () => ({
  getV1InitiateOauthFlow: vi.fn(),
  postV1ExchangeOauthCodeForTokens: vi.fn(),
  getGetV1ListCredentialsQueryKey: vi.fn(() => ["credentials"]),
}));

// The view as the guided connect step wires it: the real sign-in hook drives
// the button, so pressing it with no valid address goes through its guard.
function Zendesk() {
  const { connect, isPending, server } = useOAuthConnect({
    provider: "zendesk",
    onSuccess: vi.fn(),
  });
  const form = useForm<ApiKeyConnectFormValues>();
  return (
    <WorkflowConnectionView
      provider={{
        id: "zendesk",
        serviceId: "zendesk",
        name: "Zendesk",
        supportedAuthTypes: [AuthType.oauth2],
      }}
      options={{ onSignIn: connect, isConnecting: isPending, server }}
      form={form}
      onApiKeySubmit={vi.fn()}
      onConnected={vi.fn()}
    />
  );
}

function signInButton() {
  return screen.getByRole("button", { name: "Continue with Zendesk" });
}

describe("WorkflowConnectionView for a provider with one server per account", () => {
  afterEach(() => {
    vi.clearAllMocks();
  });

  it("says what is missing when Continue is pressed without an address", async () => {
    const user = userEvent.setup();
    render(<Zendesk />);

    expect(signInButton()).toHaveProperty("disabled", false);
    await user.click(signInButton());

    expect(
      await screen.findByText(/Enter your Zendesk account's address/),
    ).toBeTruthy();
    expect(getV1InitiateOauthFlow).not.toHaveBeenCalled();
  });

  it("says why an address that is not a Zendesk account can't sign in", async () => {
    const user = userEvent.setup();
    render(<Zendesk />);

    await user.type(screen.getByLabelText("Zendesk address"), "evil.com");
    await user.click(signInButton());

    expect(
      await screen.findByText(/Enter your Zendesk account's address/),
    ).toBeTruthy();
    expect(getV1InitiateOauthFlow).not.toHaveBeenCalled();
  });

  it("shows the problem when the field loses focus, before any press", async () => {
    const user = userEvent.setup();
    render(<Zendesk />);

    await user.type(screen.getByLabelText("Zendesk address"), "support");
    await user.tab();

    expect(
      await screen.findByText(/is Zendesk's own site, not an account/),
    ).toBeTruthy();
  });

  it("signs in on the account typed", async () => {
    vi.mocked(getV1InitiateOauthFlow).mockRejectedValue(
      new Error("stop before the sign-in window"),
    );
    const user = userEvent.setup();
    render(<Zendesk />);

    await user.type(screen.getByLabelText("Zendesk address"), "acme");
    await user.click(signInButton());

    // The sign-in carries the organization it started in: here, the
    // person's own, which the request names by leaving both headers empty.
    expect(getV1InitiateOauthFlow).toHaveBeenCalledWith(
      "zendesk",
      { server: "acme.zendesk.com" },
      { headers: { "X-Org-Id": "", "X-Team-Id": "" } },
    );
  });
});
