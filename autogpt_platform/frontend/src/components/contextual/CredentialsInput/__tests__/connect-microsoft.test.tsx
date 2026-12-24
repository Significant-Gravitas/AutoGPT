import { http, HttpResponse } from "msw";
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { server } from "@/mocks/mock-server";
import type { BlockIOCredentialsSubSchema } from "@/lib/autogpt-server-api/types";
import { ConnectCredentialDialog } from "../components/ConnectCredentialDialog/ConnectCredentialDialog";

vi.mock("@/lib/oauth-popup", async (original) => ({
  ...(await original<typeof import("@/lib/oauth-popup")>()),
  preOpenOAuthPopup: vi.fn(() => null),
}));

const account = {
  id: "work-id",
  provider: "microsoft",
  type: "oauth2",
  title: "Sam Patel",
  username: "sam@company.example",
  scopes: ["User.Read", "Mail.ReadWrite"],
  microsoft_identity: {
    tenant_id: "dca42f33-178d-462f-9fea-f4e22af3a472",
    account_id: "work-account",
    account_type: "work",
  },
};

// What an Outlook block asks for: a sign-in code yields an oauth2 credential,
// so its schema lists both.
const schema = {
  credentials_provider: ["microsoft"],
  credentials_types: ["oauth2", "device_code"],
  credentials_scopes: ["Mail.ReadWrite", "Mail.Send"],
} as unknown as BlockIOCredentialsSubSchema;

function serveMicrosoft(signIns: string[], accounts: unknown[] = []) {
  server.use(
    http.get("*/api/integrations/providers", () =>
      HttpResponse.json([{ name: "microsoft", supported_auth_types: signIns }]),
    ),
    http.get("*/api/integrations/:provider/credentials", () =>
      HttpResponse.json(accounts),
    ),
    http.get("*/api/integrations/:provider/login", () =>
      HttpResponse.json(
        {
          detail: {
            reason: "admin_consent_required",
            message: "Your Microsoft administrator needs to approve access.",
          },
        },
        { status: 400 },
      ),
    ),
    http.post("*/api/integrations/microsoft/check", () =>
      HttpResponse.json({
        verified: true,
        account_type: "work",
        message: "Connected.",
        admin_consent_url: null,
        capabilities: [
          { service: "mail", name: "Mail", status: "available", scopes: [] },
        ],
      }),
    ),
  );
}

function renderDialog() {
  const onConnected = vi.fn();
  const onClose = vi.fn();
  render(
    <ConnectCredentialDialog
      schema={schema}
      provider="microsoft"
      displayName="Microsoft"
      open
      onClose={onClose}
      onConnected={onConnected}
    />,
  );
  return { onConnected, onClose };
}

beforeEach(() => serveMicrosoft(["oauth2", "device_code"]));

describe("Connecting Microsoft for a block", () => {
  it("signs in through the browser and explains when an admin must approve", async () => {
    renderDialog();

    const signIn = await screen.findByRole("button", {
      name: "Sign in with Microsoft",
    });
    expect(screen.queryByRole("button", { name: "Continue" })).toBeNull();
    await waitFor(() => expect(signIn.hasAttribute("disabled")).toBe(false));
    fireEvent.click(signIn);

    expect(
      await screen.findByText(
        "Your Microsoft administrator needs to approve access.",
      ),
    ).toBeTruthy();
  });

  it("uses a sign-in code only where the server has no browser sign-in", async () => {
    serveMicrosoft(["device_code"]);
    renderDialog();

    expect(
      await screen.findByRole("button", { name: "Connect Microsoft" }),
    ).toBeTruthy();
    expect(
      screen.queryByRole("button", { name: "Sign in with Microsoft" }),
    ).toBeNull();
  });

  it("hands over the account once the user is done", async () => {
    serveMicrosoft(["oauth2", "device_code"], [account]);
    const { onConnected, onClose } = renderDialog();

    fireEvent.click(await screen.findByRole("button", { name: "Done" }));

    expect(onConnected).toHaveBeenCalledWith(
      expect.objectContaining({ id: "work-id" }),
    );
    expect(onClose).toHaveBeenCalledOnce();
  });
});
