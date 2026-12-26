import { http, HttpResponse } from "msw";
import type { ComponentProps } from "react";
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
  scopes: ["User.Read", "Mail.ReadWrite", "Mail.Send"],
  microsoft_identity: {
    tenant_id: "dca42f33-178d-462f-9fea-f4e22af3a472",
    account_id: "work-account",
    account_type: "work",
  },
};

const readOnly = {
  ...account,
  id: "read-only-id",
  title: "Read-only account",
  scopes: ["User.Read", "Mail.ReadWrite"],
};

let loginRequests: URL[] = [];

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
    http.get("*/api/integrations/:provider/login", ({ request }) => {
      loginRequests.push(new URL(request.url));
      return HttpResponse.json(
        {
          detail: {
            reason: "admin_consent_required",
            message: "Your Microsoft administrator needs to approve access.",
          },
        },
        { status: 400 },
      );
    }),
    http.post("*/api/integrations/microsoft/check", async ({ request }) => {
      const { credential_id } = (await request.json()) as {
        credential_id: string;
      };
      const isReadOnly = credential_id === readOnly.id;
      return HttpResponse.json({
        verified: true,
        account_type: "work",
        message: "Connected.",
        admin_consent_url: null,
        capabilities: [
          {
            service: "mail",
            name: "Mail",
            status: isReadOnly ? "permission_needed" : "available",
            scopes: isReadOnly ? ["Mail.Send"] : [],
          },
        ],
      });
    }),
  );
}

async function pressDone() {
  const done = await screen.findByRole("button", { name: "Done" });
  await waitFor(() => expect(done.hasAttribute("disabled")).toBe(false));
  fireEvent.click(done);
}

function renderDialog(
  props: Partial<ComponentProps<typeof ConnectCredentialDialog>> = {},
) {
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
      {...props}
    />,
  );
  return { onConnected, onClose };
}

beforeEach(() => {
  loginRequests = [];
  serveMicrosoft(["oauth2", "device_code"]);
});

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

    await pressDone();

    expect(onConnected).toHaveBeenCalledWith(
      expect.objectContaining({ id: "work-id" }),
    );
    expect(onClose).toHaveBeenCalledOnce();
  });

  it("starts on an account that already allows what the block needs", async () => {
    serveMicrosoft(["oauth2", "device_code"], [readOnly, account]);
    const { onConnected } = renderDialog();

    await pressDone();

    expect(onConnected).toHaveBeenCalledWith(
      expect.objectContaining({ id: "work-id" }),
    );
  });

  it("widens the account it was given instead of accepting it as it is", async () => {
    serveMicrosoft(["oauth2", "device_code"], [account, readOnly]);
    const { onConnected } = renderDialog({ credentialID: readOnly.id });

    const done = await screen.findByRole("button", { name: "Done" });
    expect(done.hasAttribute("disabled")).toBe(true);
    expect(
      screen.getByText(/doesn't allow everything needed here yet/),
    ).toBeTruthy();
    fireEvent.click(await screen.findByRole("button", { name: "Allow Mail" }));

    await waitFor(() => expect(loginRequests).toHaveLength(1));
    expect(loginRequests[0].searchParams.get("scopes")).toBe("Mail.Send");
    expect(loginRequests[0].searchParams.get("credential_id")).toBe(
      readOnly.id,
    );
    expect(onConnected).not.toHaveBeenCalled();
  });

  it("waits for a repeated check before accepting the account", async () => {
    serveMicrosoft(["oauth2", "device_code"], [account]);
    renderDialog();
    const done = await screen.findByRole("button", { name: "Done" });
    await waitFor(() => expect(done.hasAttribute("disabled")).toBe(false));

    let answer = () => {};
    const answered = new Promise<void>((resolve) => {
      answer = resolve;
    });
    server.use(
      http.post("*/api/integrations/microsoft/check", async () => {
        await answered;
        return HttpResponse.json({ detail: "Try later" }, { status: 503 });
      }),
    );
    fireEvent.click(screen.getByRole("button", { name: "Check again" }));

    try {
      await waitFor(() => expect(done.hasAttribute("disabled")).toBe(true));
    } finally {
      answer();
    }
    await waitFor(() =>
      expect(
        screen
          .getByRole("button", { name: "Check again" })
          .hasAttribute("disabled"),
      ).toBe(false),
    );
    expect(done.hasAttribute("disabled")).toBe(true);
  });

  it("does not accept an account that could not be checked", async () => {
    serveMicrosoft(["oauth2", "device_code"], [account]);
    server.use(
      http.post("*/api/integrations/microsoft/check", () =>
        HttpResponse.json({ detail: "Try later" }, { status: 503 }),
      ),
    );
    renderDialog();

    expect(await screen.findByText(/Couldn't check this account/)).toBeTruthy();
    expect(
      screen.getByRole("button", { name: "Done" }).hasAttribute("disabled"),
    ).toBe(true);
  });

  it("does not accept an account Microsoft no longer lets in", async () => {
    serveMicrosoft(["oauth2", "device_code"], [account]);
    server.use(
      http.post("*/api/integrations/microsoft/check", () =>
        HttpResponse.json(
          {
            detail: { reason: "reconnect_required", message: "Sign in again" },
          },
          { status: 400 },
        ),
      ),
    );
    renderDialog();

    expect(
      await screen.findByRole("button", { name: "Sign in again" }),
    ).toBeTruthy();
    expect(
      screen.getByRole("button", { name: "Done" }).hasAttribute("disabled"),
    ).toBe(true);
  });

  it("goes straight to signing in when adding another account", async () => {
    serveMicrosoft(["oauth2", "device_code"], [account]);
    renderDialog({
      existing: {
        credentials: [{ id: account.id, title: account.title, type: "oauth2" }],
        onUse: vi.fn(),
        isPending: false,
        error: null,
        purpose: "choose",
      } as ComponentProps<typeof ConnectCredentialDialog>["existing"],
    });

    fireEvent.click(screen.getByRole("button", { name: "Add new" }));

    expect(
      await screen.findByRole("button", { name: "Sign in with Microsoft" }),
    ).toBeTruthy();
  });
});
