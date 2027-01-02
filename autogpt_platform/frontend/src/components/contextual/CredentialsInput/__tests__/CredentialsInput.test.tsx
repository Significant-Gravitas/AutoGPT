import {
  act,
  render,
  screen,
  cleanup,
  fireEvent,
  waitFor,
} from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type {
  BlockIOCredentialsSubSchema,
  CredentialsMetaInput,
  CredentialsMetaResponse,
} from "@/lib/autogpt-server-api";
import { http, HttpResponse } from "msw";
import React from "react";
import { server } from "@/mocks/mock-server";
import { CredentialsActionsContext } from "@/providers/agent-credentials/credentials-provider";
import { CredentialsInput } from "../CredentialsInput";

// The default variant mounts ConnectCredentialDialog, which reads the pure
// getConnectableCredentialTypes helper — keep it while stubbing the hook.
vi.mock("@/hooks/useCredentials", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/hooks/useCredentials")>()),
  default: vi.fn(),
}));
vi.mock("@/lib/autogpt-server-api/context", () => ({
  useBackendAPI: vi.fn(),
  BackendAPIProvider: ({ children }: { children: React.ReactNode }) => children,
}));
vi.mock("@/components/molecules/Toast/use-toast", () => ({
  toast: vi.fn(),
  useToast: () => ({ toast: vi.fn(), dismiss: vi.fn(), toasts: [] }),
}));
vi.mock("@/lib/oauth-popup", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/oauth-popup")>()),
  openOAuthPopup: vi.fn(),
  preOpenOAuthPopup: vi.fn(() => null),
}));
vi.mock("@/app/api/__generated__/endpoints/mcp/mcp", () => ({
  postV2InitiateOauthLoginForAnMcpServer: vi.fn(),
}));
// The unified connect dialog's method picker pulls in the OAuth and API-key
// connect hooks; a stub keeps the default-variant test on the dialog itself.
vi.mock(
  "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/components/ConnectMethodView/ConnectMethodView",
  () => ({
    ConnectMethodView: ({ provider }: { provider: { name: string } }) => (
      <div data-testid="connect-method-view">
        Connect AutoGPT to {provider.name}
      </div>
    ),
  }),
);

import { postV2InitiateOauthLoginForAnMcpServer } from "@/app/api/__generated__/endpoints/mcp/mcp";
import { toast } from "@/components/molecules/Toast/use-toast";
import useCredentials from "@/hooks/useCredentials";
import { useBackendAPI } from "@/lib/autogpt-server-api/context";
import { NOT_APPROVED_YET } from "@/lib/mcp-oauth";
import { OAuthCallbackError } from "@/lib/oauth-callback";
import {
  OAUTH_ERROR_WINDOW_CLOSED,
  openOAuthPopup,
  preOpenOAuthPopup,
} from "@/lib/oauth-popup";

const mockUseCredentials = useCredentials as unknown as ReturnType<
  typeof vi.fn
>;
const mockUseBackendAPI = useBackendAPI as unknown as ReturnType<typeof vi.fn>;
const mockOpenOAuthPopup = openOAuthPopup as unknown as ReturnType<
  typeof vi.fn
>;
const mockPreOpenOAuthPopup = preOpenOAuthPopup as unknown as ReturnType<
  typeof vi.fn
>;
const mockToast = toast as unknown as ReturnType<typeof vi.fn>;

const baseSchema: BlockIOCredentialsSubSchema = {
  type: "object",
  properties: {},
  credentials_provider: ["codex"],
  credentials_types: ["oauth2"],
  credentials_scopes: ["drive.file", "drive.metadata"],
};

type CredentialsReturn = NonNullable<ReturnType<typeof useCredentials>>;
type BackendAPI = ReturnType<typeof useBackendAPI>;

function makeCredentialsReturn(overrides: Partial<CredentialsReturn> = {}) {
  return {
    provider: "google",
    providerName: "Google",
    savedCredentials: [],
    allProviderCredentials: [],
    upgradeableCredentials: [],
    supportsApiKey: false,
    supportsOAuth2: true,
    supportsUserPassword: false,
    supportsHostScoped: false,
    isLoading: false,
    isSystemProvider: false,
    schema: baseSchema,
    oAuthCallback: vi.fn().mockResolvedValue({
      id: "new-cred",
      type: "oauth2",
      title: "Connected Google",
      provider: "google",
      scopes: ["drive.file", "drive.metadata"],
    }),
    mcpOAuthCallback: vi.fn(),
    createAPIKeyCredentials: vi.fn(),
    createUserPasswordCredentials: vi.fn(),
    createHostScopedCredentials: vi.fn(),
    deleteCredentials: vi.fn(),
    discriminatorValue: undefined,
    ...overrides,
  };
}

function makeBackendAPI(overrides: Partial<BackendAPI> = {}) {
  return {
    oAuthLogin: vi.fn().mockResolvedValue({
      login_url: "https://accounts.google.com/o/oauth2/auth",
      state_token: "state-xyz",
    }),
    onWebSocketMessage: vi.fn().mockReturnValue(() => {}),
    connectWebSocket: vi.fn().mockResolvedValue(undefined),
    sendWebSocketMessage: vi.fn(),
    ...overrides,
  };
}

beforeEach(() => {
  vi.clearAllMocks();
  mockUseBackendAPI.mockReturnValue(makeBackendAPI());
});

afterEach(() => {
  cleanup();
});

// These cover useCredentialsInput's direct OAuth flow (pre-opened popup,
// abort/supersede handling). variant="node" wires the add-credential button
// straight to that flow; the default variant routes through
// ConnectCredentialDialog instead.
describe("CredentialsInput – OAuth flow", () => {
  it("clears a credential retained from a different transport provider", async () => {
    const onSelectCredentials = vi.fn();
    mockUseCredentials.mockReturnValue(
      makeCredentialsReturn({
        provider: "codex",
        providerName: "Codex",
        savedCredentials: [],
      }),
    );

    render(
      <CredentialsInput
        schema={baseSchema}
        selectedCredentials={{
          id: "openai-key",
          provider: "openai",
          type: "api_key",
          title: "OpenAI key",
        }}
        onSelectCredentials={onSelectCredentials}
        showTitle={false}
      />,
    );

    await waitFor(() =>
      expect(onSelectCredentials).toHaveBeenCalledWith(undefined),
    );
  });

  it("shows OpenAI branding while routing ChatGPT sign-in through Codex", async () => {
    const oAuthLoginMock = vi.fn().mockResolvedValue({
      login_url: "https://auth.openai.com/codex/device",
      state_token: "state-codex",
    });
    mockUseBackendAPI.mockReturnValue(
      makeBackendAPI({ oAuthLogin: oAuthLoginMock }),
    );
    mockUseCredentials.mockReturnValue(
      makeCredentialsReturn({
        provider: "codex",
        providerName: "OpenAI",
        schema: {
          ...baseSchema,
          credentials_provider: ["codex"],
          credentials_scopes: [],
        },
      }),
    );
    mockOpenOAuthPopup.mockReturnValue({
      promise: Promise.resolve({ code: "login-id", state: "state-codex" }),
      cleanup: { abort: vi.fn() },
      popupBlocked: false,
      fallbackBlocked: false,
    });

    render(
      <CredentialsInput
        schema={{
          ...baseSchema,
          credentials_provider: ["codex"],
          credentials_scopes: [],
        }}
        onSelectCredentials={vi.fn()}
        showTitle
        variant="node"
      />,
    );

    expect(await screen.findByText("OpenAI credentials")).toBeDefined();
    const signInButton = screen.getByRole("button", {
      name: "Sign in with ChatGPT",
    });
    fireEvent.click(signInButton);

    await waitFor(() => {
      expect(oAuthLoginMock).toHaveBeenCalledWith("codex", [], undefined);
      expect(mockOpenOAuthPopup).toHaveBeenCalledWith(
        expect.any(String),
        expect.objectContaining({
          sameOriginFlow: true,
          useCrossOriginListeners: true,
        }),
      );
    });
  });

  it("clicking the Add account button calls oAuthLogin without a credentialID", async () => {
    const oAuthLoginMock = vi.fn().mockResolvedValue({
      login_url: "https://accounts.google.com/o/oauth2/auth",
      state_token: "state-xyz",
    });
    mockUseBackendAPI.mockReturnValue(
      makeBackendAPI({ oAuthLogin: oAuthLoginMock }),
    );

    mockUseCredentials.mockReturnValue(makeCredentialsReturn());

    mockOpenOAuthPopup.mockReturnValue({
      promise: Promise.resolve({ code: "code-2", state: "state-xyz" }),
      cleanup: { abort: vi.fn() },
    });

    render(
      <CredentialsInput
        schema={baseSchema}
        onSelectCredentials={vi.fn()}
        showTitle={false}
        variant="node"
      />,
    );

    const addAccountButton = await screen.findByRole("button", {
      name: /add account/i,
    });
    fireEvent.click(addAccountButton);

    await waitFor(() => {
      expect(oAuthLoginMock).toHaveBeenCalledWith(
        "google",
        ["drive.file", "drive.metadata"],
        undefined,
      );
    });
  });

  it("pre-opens the window before the oAuthLogin await and passes it to openOAuthPopup", async () => {
    const fakeWindow = { closed: false, close: vi.fn() };
    const callOrder: string[] = [];
    mockPreOpenOAuthPopup.mockImplementation(() => {
      callOrder.push("preOpen");
      return fakeWindow;
    });

    const oAuthLoginMock = vi.fn().mockImplementation(async () => {
      callOrder.push("initiate");
      return {
        login_url: "https://accounts.google.com/o/oauth2/auth",
        state_token: "state-xyz",
      };
    });
    mockUseBackendAPI.mockReturnValue(
      makeBackendAPI({ oAuthLogin: oAuthLoginMock }),
    );
    mockUseCredentials.mockReturnValue(makeCredentialsReturn());
    mockOpenOAuthPopup.mockReturnValue({
      promise: Promise.resolve({ code: "code-2", state: "state-xyz" }),
      cleanup: { abort: vi.fn() },
      popupBlocked: false,
      fallbackBlocked: false,
    });

    render(
      <CredentialsInput
        schema={baseSchema}
        onSelectCredentials={vi.fn()}
        showTitle={false}
        variant="node"
      />,
    );

    fireEvent.click(
      await screen.findByRole("button", { name: /add account/i }),
    );
    await waitFor(() => expect(mockOpenOAuthPopup).toHaveBeenCalled());

    // The window must be opened synchronously, before the login-URL request —
    // after an await iOS Safari blocks every window.open().
    expect(callOrder).toEqual(["preOpen", "initiate"]);
    expect(mockOpenOAuthPopup).toHaveBeenCalledWith(
      "https://accounts.google.com/o/oauth2/auth",
      expect.objectContaining({
        stateToken: "state-xyz",
        preOpenedWindow: fakeWindow,
        useCrossOriginListeners: true,
        sameOriginFlow: false,
      }),
    );
  });

  it("shows the blocked-popup toast and modal copy when the popup is blocked", async () => {
    mockPreOpenOAuthPopup.mockReturnValue(null);
    mockUseCredentials.mockReturnValue(makeCredentialsReturn());
    mockOpenOAuthPopup.mockReturnValue({
      promise: new Promise(() => {}), // flow stays in flight
      cleanup: { abort: vi.fn() },
      popupBlocked: true,
      fallbackBlocked: false,
    });

    render(
      <CredentialsInput
        schema={baseSchema}
        onSelectCredentials={vi.fn()}
        showTitle={false}
        variant="node"
      />,
    );

    fireEvent.click(
      await screen.findByRole("button", { name: /add account/i }),
    );

    await waitFor(() =>
      expect(mockToast).toHaveBeenCalledWith(
        expect.objectContaining({ title: "The sign-in opened in a new tab" }),
      ),
    );
    // The waiting modal must direct the user to the fallback tab instead of
    // to a popup that doesn't exist.
    expect(
      await screen.findByText(/blocked the sign-in window/i),
    ).toBeDefined();
  });

  it("closes the pre-opened window when the login-URL request fails", async () => {
    const fakeWindow = { closed: false, close: vi.fn() };
    mockPreOpenOAuthPopup.mockReturnValue(fakeWindow);

    const oAuthLoginMock = vi
      .fn()
      .mockRejectedValue(new Error("provider not configured"));
    mockUseBackendAPI.mockReturnValue(
      makeBackendAPI({ oAuthLogin: oAuthLoginMock }),
    );
    mockUseCredentials.mockReturnValue(makeCredentialsReturn());

    render(
      <CredentialsInput
        schema={baseSchema}
        onSelectCredentials={vi.fn()}
        showTitle={false}
        variant="node"
      />,
    );

    fireEvent.click(
      await screen.findByRole("button", { name: /add account/i }),
    );

    // The failure happens before openOAuthPopup adopts the window, so the
    // flow still owns the dangling about:blank window and must close it.
    await waitFor(() => expect(fakeWindow.close).toHaveBeenCalled());
    expect(mockOpenOAuthPopup).not.toHaveBeenCalled();
  });

  describe("an MCP sign-in that comes back without a code", () => {
    const mcpSchema: BlockIOCredentialsSubSchema = {
      type: "object",
      properties: {},
      credentials_provider: ["mcp"],
      credentials_types: ["oauth2"],
    };

    async function signInEndingWith(error: Error, usesDocument: boolean) {
      mockUseCredentials.mockReturnValue(
        makeCredentialsReturn({
          provider: "mcp",
          providerName: "MCP",
          schema: mcpSchema,
          discriminatorValue: "https://mcp.vendor.example/mcp",
        }),
      );
      vi.mocked(postV2InitiateOauthLoginForAnMcpServer).mockResolvedValue({
        status: 200,
        data: {
          login_url: "https://auth.vendor.example/authorize",
          state_token: "state-mcp",
          uses_client_metadata_document: usesDocument,
        },
        headers: new Headers(),
      });
      mockOpenOAuthPopup.mockImplementation(() => ({
        promise: Promise.reject(error),
        cleanup: { abort: vi.fn() },
        popupBlocked: false,
        fallbackBlocked: false,
      }));
      render(
        <CredentialsInput
          schema={mcpSchema}
          onSelectCredentials={vi.fn()}
          showTitle={false}
          variant="node"
        />,
      );
      fireEvent.click(
        await screen.findByRole("button", { name: /add account/i }),
      );
    }

    it("says the server may not have approved AutoGPT, where it named AutoGPT by its document", async () => {
      await signInEndingWith(new OAuthCallbackError("failed", null), true);

      expect(
        await screen.findByText(
          `The mcp.vendor.example sign-in didn't work. ${NOT_APPROVED_YET}`,
        ),
      ).toBeDefined();
    });

    it("says nothing of approval for a sign-in that didn't use the document", async () => {
      await signInEndingWith(new OAuthCallbackError("failed", null), false);

      expect(
        await screen.findByText(
          "The mcp.vendor.example sign-in didn't work. Nothing changed. Please try again.",
        ),
      ).toBeDefined();
      expect(screen.queryByText(/approved AutoGPT/)).toBeNull();
    });

    it("leaves a closed window an unfinished sign-in, said plainly", async () => {
      await signInEndingWith(new Error(OAUTH_ERROR_WINDOW_CLOSED), true);

      await waitFor(() =>
        expect(mockToast).toHaveBeenCalledWith(
          expect.objectContaining({
            title: "The mcp.vendor.example sign-in wasn't finished",
          }),
        ),
      );
      expect(screen.queryByText(/approved AutoGPT/)).toBeNull();
    });
  });

  it("closes the pre-opened window and skips adoption when unmounted mid-initiation", async () => {
    const fakeWindow = { closed: false, close: vi.fn() };
    mockPreOpenOAuthPopup.mockReturnValue(fakeWindow);

    let resolveLogin: (value: unknown) => void = () => {};
    const oAuthLoginMock = vi.fn().mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveLogin = resolve;
        }),
    );
    mockUseBackendAPI.mockReturnValue(
      makeBackendAPI({ oAuthLogin: oAuthLoginMock }),
    );
    mockUseCredentials.mockReturnValue(makeCredentialsReturn());
    mockOpenOAuthPopup.mockReturnValue({
      promise: Promise.resolve({ code: "code-2", state: "state-xyz" }),
      cleanup: { abort: vi.fn() },
    });

    const { unmount } = render(
      <CredentialsInput
        schema={baseSchema}
        onSelectCredentials={vi.fn()}
        showTitle={false}
        variant="node"
      />,
    );

    fireEvent.click(
      await screen.findByRole("button", { name: /add account/i }),
    );
    await waitFor(() => expect(oAuthLoginMock).toHaveBeenCalled());

    // Unmount while the login-URL request is still in flight — the cleanup
    // must close the pre-opened window immediately.
    unmount();
    expect(fakeWindow.close).toHaveBeenCalled();

    // When the request resolves, the stale continuation must not adopt the
    // window into a new OAuth popup.
    resolveLogin({
      login_url: "https://accounts.google.com/o/oauth2/auth",
      state_token: "state-xyz",
    });
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(mockOpenOAuthPopup).not.toHaveBeenCalled();
  });

  it("a superseded flow does not clear the newer flow's abort handler", async () => {
    const windowA = { closed: false, close: vi.fn() };
    const windowB = { closed: false, close: vi.fn() };
    mockPreOpenOAuthPopup
      .mockReturnValueOnce(windowA)
      .mockReturnValueOnce(windowB);

    let resolveA: (value: unknown) => void = () => {};
    let resolveB: (value: unknown) => void = () => {};
    const oAuthLoginMock = vi
      .fn()
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            resolveA = resolve;
          }),
      )
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            resolveB = resolve;
          }),
      );
    mockUseBackendAPI.mockReturnValue(
      makeBackendAPI({ oAuthLogin: oAuthLoginMock }),
    );
    mockUseCredentials.mockReturnValue(makeCredentialsReturn());

    const abortB = vi.fn();
    mockOpenOAuthPopup.mockReturnValue({
      promise: new Promise(() => {}), // flow stays in flight
      cleanup: { abort: abortB },
    });

    const { unmount } = render(
      <CredentialsInput
        schema={baseSchema}
        onSelectCredentials={vi.fn()}
        showTitle={false}
        variant="node"
      />,
    );

    const addAccountButton = await screen.findByRole("button", {
      name: /add account/i,
    });

    // Flow A starts, then flow B supersedes it while A's request is pending.
    fireEvent.click(addAccountButton);
    await waitFor(() => expect(oAuthLoginMock).toHaveBeenCalledTimes(1));
    fireEvent.click(addAccountButton);
    await waitFor(() => expect(oAuthLoginMock).toHaveBeenCalledTimes(2));

    // Starting B closes A's still-pending pre-opened window.
    expect(windowA.close).toHaveBeenCalled();

    // B's request resolves first and registers its abort handler.
    resolveB({
      login_url: "https://accounts.google.com/o/oauth2/auth",
      state_token: "state-xyz",
    });
    await waitFor(() => expect(mockOpenOAuthPopup).toHaveBeenCalledTimes(1));

    // A's request resolves late — its continuation must bail without
    // nulling B's abort handler in its finally block.
    resolveA({
      login_url: "https://accounts.google.com/o/oauth2/auth",
      state_token: "state-xyz",
    });
    await new Promise((resolve) => setTimeout(resolve, 0));

    // Unmount must still reach B's abort — i.e. A's finally did not clear it.
    unmount();
    expect(abortB).toHaveBeenCalled();
  });
});

describe("CredentialsInput – device auth", () => {
  const deviceSchema = {
    credentials_provider: ["stripe_link"],
    // Both: a device-code grant yields an oauth2-shaped credential, so the
    // block accepts oauth2 while device_code is how it is obtained.
    credentials_types: ["oauth2", "device_code"],
    credentials_scopes: ["userinfo:read"],
  } as unknown as BlockIOCredentialsSubSchema;

  function renderDeviceInput() {
    mockUseCredentials.mockReturnValue(
      makeCredentialsReturn({
        provider: "stripe_link",
        providerName: "Stripe Link",
        schema: deviceSchema,
        savedCredentials: [],
        supportsOAuth2: false,
        supportsDeviceCode: true,
      } as any),
    );
    return render(
      <CredentialsInput
        schema={deviceSchema}
        selectedCredentials={undefined}
        onSelectCredentials={vi.fn()}
        variant="node"
      />,
    );
  }

  // The regression: this path had no device_code branch, so "Add account"
  // fell through to OAuth and the backend answered "Provider 'stripe_link'
  // does not support OAuth" — the blocks were unconnectable from the builder.
  it("opens the device auth flow instead of an OAuth popup", async () => {
    renderDeviceInput();

    fireEvent.click(screen.getByText("Add account"));

    await waitFor(() => {
      expect(screen.getByText(/device authorization/i)).toBeTruthy();
    });
    expect(mockOpenOAuthPopup).not.toHaveBeenCalled();
    expect(mockPreOpenOAuthPopup).not.toHaveBeenCalled();
  });

  it("switches a builder node to the Microsoft account just chosen", async () => {
    const chosen = {
      id: "second",
      provider: "microsoft",
      type: "oauth2",
      title: "Second account",
      scopes: ["userinfo:read"],
    };
    server.use(
      http.get("*/api/integrations/providers", () =>
        HttpResponse.json([
          {
            name: "microsoft",
            supported_auth_types: ["oauth2", "device_code"],
          },
        ]),
      ),
      http.get("*/api/integrations/:provider/credentials", () =>
        HttpResponse.json([chosen]),
      ),
      http.post("*/api/integrations/microsoft/check", () =>
        HttpResponse.json({
          verified: true,
          account_type: "personal",
          message: "Connected.",
          admin_consent_url: null,
          capabilities: [],
        }),
      ),
    );
    const schema = {
      ...deviceSchema,
      credentials_provider: ["microsoft"],
    } as unknown as BlockIOCredentialsSubSchema;
    const first = { ...chosen, id: "first", title: "First account" };
    mockUseCredentials.mockReturnValue(
      makeCredentialsReturn({
        provider: "microsoft",
        providerName: "Microsoft",
        schema,
        savedCredentials: [first],
        allProviderCredentials: [first],
        supportsOAuth2: false,
        supportsDeviceCode: true,
      } as any),
    );
    const onSelect = vi.fn();
    const upsert = vi.fn();
    render(
      <CredentialsActionsContext.Provider value={{ reload: vi.fn(), upsert }}>
        <CredentialsInput
          schema={schema}
          selectedCredentials={first as unknown as CredentialsMetaInput}
          onSelectCredentials={onSelect}
          variant="node"
        />
      </CredentialsActionsContext.Provider>,
    );

    fireEvent.click(
      await screen.findByRole("button", { name: "Connect another account" }),
    );
    const done = await screen.findByRole("button", { name: "Done" });
    await waitFor(() => expect(done.hasAttribute("disabled")).toBe(false));
    fireEvent.click(done);

    expect(onSelect).toHaveBeenCalledWith({
      id: "second",
      provider: "microsoft",
      type: "oauth2",
      title: "Second account",
    });
    // Or the list, not yet reloaded, would report the new account as removed.
    expect(upsert).toHaveBeenCalledWith(
      "microsoft",
      expect.objectContaining({ id: "second" }),
    );
  });

  it("opens Microsoft's own sign-in view from a builder node", async () => {
    server.use(
      http.get("*/api/integrations/providers", () =>
        HttpResponse.json([
          {
            name: "microsoft",
            supported_auth_types: ["oauth2", "device_code"],
          },
        ]),
      ),
      http.get("*/api/integrations/:provider/credentials", () =>
        HttpResponse.json([]),
      ),
    );
    const schema = {
      ...deviceSchema,
      credentials_provider: ["microsoft"],
    } as unknown as BlockIOCredentialsSubSchema;
    mockUseCredentials.mockReturnValue(
      makeCredentialsReturn({
        provider: "microsoft",
        providerName: "Microsoft",
        schema,
        supportsOAuth2: false,
        supportsDeviceCode: true,
      } as any),
    );
    render(
      <CredentialsInput
        schema={schema}
        selectedCredentials={undefined}
        onSelectCredentials={vi.fn()}
        variant="node"
      />,
    );

    expect(
      document.querySelector('img[src="/integrations/microsoft.webp"]'),
    ).not.toBeNull();
    fireEvent.click(screen.getByText("Add account"));

    expect(
      await screen.findByRole("button", { name: "Sign in with Microsoft" }),
    ).toBeTruthy();
    expect(screen.queryByText(/device authorization/i)).toBeNull();
  });
});
function StatefulCredentialsInput({
  initial,
  onSelectionChange,
  onAutoSelect,
  variant,
  schema = baseSchema,
  isOptional,
  autoSelect,
}: {
  initial?: CredentialsMetaInput;
  onSelectionChange?: (credential?: CredentialsMetaInput) => void;
  // Given, the input's own changes come here instead
  onAutoSelect?: (credential?: CredentialsMetaInput) => void;
  variant?: "default" | "node";
  schema?: BlockIOCredentialsSubSchema;
  isOptional?: boolean;
  autoSelect?: boolean;
}) {
  const [selected, setSelected] = React.useState<
    CredentialsMetaInput | undefined
  >(initial);

  function handleSelectionChange(credential?: CredentialsMetaInput) {
    setSelected(credential);
    onSelectionChange?.(credential);
  }

  function handleAutoSelect(credential?: CredentialsMetaInput) {
    setSelected(credential);
    onAutoSelect?.(credential);
  }

  return (
    <CredentialsInput
      schema={schema}
      selectedCredentials={selected}
      onSelectCredentials={handleSelectionChange}
      onAutoSelectCredentials={onAutoSelect ? handleAutoSelect : undefined}
      showTitle={false}
      variant={variant}
      isOptional={isOptional}
      autoSelect={autoSelect}
    />
  );
}

describe("CredentialsInput – None on an optional field", () => {
  const ownCredential = {
    id: "own-exa",
    provider: "exa",
    type: "api_key" as const,
    title: "My Exa key",
  };
  const exaSchema: BlockIOCredentialsSubSchema = {
    type: "object",
    properties: {},
    credentials_provider: ["exa"],
    credentials_types: ["api_key"],
  };

  beforeEach(() => {
    mockUseCredentials.mockReturnValue(
      makeCredentialsReturn({
        provider: "exa",
        providerName: "Exa",
        schema: exaSchema,
        savedCredentials: [ownCredential],
        allProviderCredentials: [ownCredential],
        supportsApiKey: true,
        supportsOAuth2: false,
      }),
    );
  });

  // Lets every pending effect run, so an auto-select would have happened
  async function settle() {
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
  }

  it("sticks on a field that started on its only key", async () => {
    const onSelectionChange = vi.fn();
    render(
      <StatefulCredentialsInput
        schema={exaSchema}
        isOptional
        initial={{
          id: ownCredential.id,
          provider: "exa",
          type: "api_key",
          title: ownCredential.title,
        }}
        onSelectionChange={onSelectionChange}
      />,
    );

    fireEvent.change(
      screen.getByRole("combobox", { name: "Select Exa credential" }),
      { target: { value: "__none__" } },
    );
    await settle();

    expect(onSelectionChange.mock.calls).toEqual([[undefined]]);
    expect(
      (
        screen.getByRole("combobox", {
          name: "Select Exa credential",
        }) as HTMLSelectElement
      ).value,
    ).toBe("__none__");
  });

  it("an input told not to pick a key leaves an empty field empty", async () => {
    const onSelectionChange = vi.fn();
    render(
      <StatefulCredentialsInput
        schema={exaSchema}
        isOptional
        autoSelect={false}
        onSelectionChange={onSelectionChange}
      />,
    );

    await settle();

    expect(onSelectionChange).not.toHaveBeenCalled();
  });
});

describe("CredentialsInput – blocks that refuse the platform's keys", () => {
  const systemCredential = {
    id: "system-exa",
    provider: "exa",
    type: "api_key" as const,
    title: "Use Credits for Exa search",
    is_system: true,
  };
  const ownCredential = {
    id: "own-exa",
    provider: "exa",
    type: "api_key" as const,
    title: "My Exa key",
  };
  const exaSchema: BlockIOCredentialsSubSchema = {
    type: "object",
    properties: {},
    credentials_provider: ["exa"],
    credentials_types: ["api_key"],
  };

  function mockExa(savedCredentials: CredentialsMetaResponse[]) {
    mockUseCredentials.mockReturnValue(
      makeCredentialsReturn({
        provider: "exa",
        providerName: "Exa",
        schema: exaSchema,
        savedCredentials,
        allProviderCredentials: savedCredentials,
        supportsApiKey: true,
        supportsOAuth2: false,
      }),
    );
  }

  it("does not auto-select the system credential for such a block", async () => {
    const onSelectionChange = vi.fn();
    mockExa([systemCredential]);

    render(
      <StatefulCredentialsInput
        schema={{ ...exaSchema, refuses_platform_credentials: true }}
        onSelectionChange={onSelectionChange}
      />,
    );

    // The hook has loaded this block's schema, and the provider's credentials
    // have reached the component...
    await waitFor(() =>
      expect(
        mockUseCredentials.mock.calls.some(
          ([schema]) => schema?.refuses_platform_credentials === true,
        ),
      ).toBe(true),
    );
    // ...then flush every pending effect and task, so the auto-select effect
    // has had its chance to run, before asserting it chose nothing.
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
    expect(onSelectionChange).not.toHaveBeenCalled();
  });

  it("auto-selects the user's own credential next to the system one", async () => {
    const onSelectionChange = vi.fn();
    mockExa([systemCredential, ownCredential]);

    render(
      <StatefulCredentialsInput
        schema={{ ...exaSchema, refuses_platform_credentials: true }}
        onSelectionChange={onSelectionChange}
      />,
    );

    await waitFor(() =>
      expect(onSelectionChange).toHaveBeenCalledWith({
        id: ownCredential.id,
        provider: "exa",
        title: ownCredential.title,
        type: ownCredential.type,
      }),
    );
  });

  it("lets go of a refused system credential, and leaves the user's own to pick where it doesn't select by itself", async () => {
    const onSelectionChange = vi.fn();
    mockExa([systemCredential, ownCredential]);

    render(
      <StatefulCredentialsInput
        schema={{ ...exaSchema, refuses_platform_credentials: true }}
        initial={{
          id: systemCredential.id,
          provider: "exa",
          title: systemCredential.title,
          type: systemCredential.type,
        }}
        onSelectionChange={onSelectionChange}
        autoSelect={false}
      />,
    );

    await waitFor(() =>
      expect(onSelectionChange).toHaveBeenCalledWith(undefined),
    );
    expect(onSelectionChange).toHaveBeenCalledTimes(1);
    expect(
      await screen.findByRole("option", { name: /My Exa key/ }),
    ).toBeDefined();
  });

  it("still auto-selects a lone system credential for other blocks", async () => {
    const onSelectionChange = vi.fn();
    mockExa([systemCredential]);

    render(
      <StatefulCredentialsInput
        schema={exaSchema}
        onSelectionChange={onSelectionChange}
      />,
    );

    await waitFor(() =>
      expect(onSelectionChange).toHaveBeenCalledWith({
        id: systemCredential.id,
        provider: "exa",
        title: systemCredential.title,
        type: systemCredential.type,
      }),
    );
  });

  it("does not offer the system credential for such a block", async () => {
    const otherCredential = {
      ...ownCredential,
      id: "other-exa",
      title: "Other Exa key",
    };
    mockExa([systemCredential, ownCredential, otherCredential]);

    render(
      <StatefulCredentialsInput
        schema={{ ...exaSchema, refuses_platform_credentials: true }}
      />,
    );

    const picker = (await screen.findByRole("combobox", {
      name: "Select Exa credential",
    })) as HTMLSelectElement;
    expect(Array.from(picker.options, (option) => option.value)).toEqual([
      "__none__",
      ownCredential.id,
      otherCredential.id,
    ]);
  });

  it("lets go of a system credential such a block was given, for the user's own", async () => {
    const onSelectionChange = vi.fn();
    mockExa([systemCredential, ownCredential]);

    render(
      <StatefulCredentialsInput
        schema={{ ...exaSchema, refuses_platform_credentials: true }}
        initial={{
          id: systemCredential.id,
          provider: "exa",
          type: "api_key",
          title: systemCredential.title,
        }}
        onSelectionChange={onSelectionChange}
      />,
    );

    // Straight to the user's key: a pass through "none" would read as the
    // user's own choice to the form around the picker
    await waitFor(() =>
      expect(onSelectionChange.mock.calls).toEqual([
        [
          {
            id: ownCredential.id,
            provider: "exa",
            title: ownCredential.title,
            type: ownCredential.type,
          },
        ],
      ]),
    );
  });

  it.each([
    {
      case: "one key of their own",
      saved: () => [systemCredential, ownCredential],
      notice:
        "This step keeps what it creates in your Exa account, so it can't use the platform's Exa key. Now using My Exa key.",
    },
    {
      case: "no key of their own",
      saved: () => [systemCredential],
      notice:
        "This step keeps what it creates in your Exa account, so it can't use the platform's Exa key. Add your own Exa key.",
    },
    {
      case: "several keys of their own",
      saved: () => [
        systemCredential,
        ownCredential,
        { ...ownCredential, id: "other-exa", title: "Other Exa key" },
      ],
      notice:
        "This step keeps what it creates in your Exa account, so it can't use the platform's Exa key. Choose one of your own Exa keys.",
    },
  ])(
    "says why it let go of the system credential, for a user with $case",
    async ({ saved, notice }) => {
      mockExa(saved());

      render(
        <StatefulCredentialsInput
          schema={{ ...exaSchema, refuses_platform_credentials: true }}
          initial={{
            id: systemCredential.id,
            provider: "exa",
            type: "api_key",
            title: systemCredential.title,
          }}
        />,
      );

      expect(await screen.findByText(notice)).toBeDefined();
    },
  );

  it("stops saying so once the user picks a key", async () => {
    mockExa([
      systemCredential,
      ownCredential,
      { ...ownCredential, id: "other-exa", title: "Other Exa key" },
    ]);

    render(
      <StatefulCredentialsInput
        schema={{ ...exaSchema, refuses_platform_credentials: true }}
        initial={{
          id: systemCredential.id,
          provider: "exa",
          type: "api_key",
          title: systemCredential.title,
        }}
      />,
    );

    expect(
      await screen.findByText(/can't use the platform's Exa key/),
    ).toBeDefined();
    const picker = screen.getByRole("combobox", {
      name: "Select Exa credential",
    }) as HTMLSelectElement;
    fireEvent.change(picker, { target: { value: "other-exa" } });

    await waitFor(() => expect(picker.value).toBe("other-exa"));
    expect(screen.queryByText(/can't use the platform's Exa key/)).toBeNull();
  });

  it("says nothing of the kind for a field that started empty", async () => {
    const onSelectionChange = vi.fn();
    mockExa([systemCredential, ownCredential]);

    render(
      <StatefulCredentialsInput
        schema={{ ...exaSchema, refuses_platform_credentials: true }}
        onSelectionChange={onSelectionChange}
      />,
    );

    await waitFor(() => expect(onSelectionChange).toHaveBeenCalledTimes(1));
    expect(screen.queryByText(/can't use the platform's Exa key/)).toBeNull();
  });

  // Only a platform key such a block still holds is swapped in one step. A key
  // that's gone, or one that doesn't fit an ordinary field, passes through
  // "none" as before, so a form around the picker asks the user.
  it.each([
    {
      case: "a key that's gone, on such a block",
      refuses: true,
      initialID: "deleted-exa",
      known: [] as CredentialsMetaResponse[],
    },
    {
      case: "a key that doesn't fit an ordinary field",
      refuses: false,
      initialID: "unfit-exa",
      known: [{ ...ownCredential, id: "unfit-exa", title: "Unfit Exa key" }],
    },
    {
      case: "a key of the user's own that doesn't fit such a block's field",
      refuses: true,
      initialID: "unfit-exa",
      known: [{ ...ownCredential, id: "unfit-exa", title: "Unfit Exa key" }],
    },
  ])("passes through none for $case", async ({ refuses, initialID, known }) => {
    const onSelectionChange = vi.fn();
    mockUseCredentials.mockReturnValue(
      makeCredentialsReturn({
        provider: "exa",
        providerName: "Exa",
        schema: exaSchema,
        savedCredentials: [ownCredential],
        allProviderCredentials: [ownCredential, ...known],
        supportsApiKey: true,
        supportsOAuth2: false,
      }),
    );

    render(
      <StatefulCredentialsInput
        schema={{
          ...exaSchema,
          ...(refuses ? { refuses_platform_credentials: true } : {}),
        }}
        initial={{
          id: initialID,
          provider: "exa",
          type: "api_key",
          title: "Old Exa key",
        }}
        onSelectionChange={onSelectionChange}
      />,
    );

    await waitFor(() => expect(onSelectionChange).toHaveBeenCalledTimes(2));
    expect(onSelectionChange.mock.calls).toEqual([
      [undefined],
      [
        {
          id: ownCredential.id,
          provider: "exa",
          title: ownCredential.title,
          type: ownCredential.type,
        },
      ],
    ]);
    expect(screen.queryByText(/can't use the platform's Exa key/)).toBeNull();
  });

  it("lets go of such a credential for none when the user has several keys", async () => {
    const onSelectionChange = vi.fn();
    const otherCredential = {
      ...ownCredential,
      id: "other-exa",
      title: "Other Exa key",
    };
    mockExa([systemCredential, ownCredential, otherCredential]);

    render(
      <StatefulCredentialsInput
        schema={{ ...exaSchema, refuses_platform_credentials: true }}
        initial={{
          id: systemCredential.id,
          provider: "exa",
          type: "api_key",
          title: systemCredential.title,
        }}
        onSelectionChange={onSelectionChange}
      />,
    );

    const picker = (await screen.findByRole("combobox", {
      name: "Select Exa credential",
    })) as HTMLSelectElement;
    await waitFor(() => expect(picker.value).toBe("__none__"));
    expect(onSelectionChange.mock.calls).toEqual([[undefined]]);
  });

  it("reports a change it makes by itself apart from the user's pick, to a form that asks", async () => {
    const onSelectionChange = vi.fn();
    const onAutoSelect = vi.fn();
    const otherCredential = {
      ...ownCredential,
      id: "other-exa",
      title: "Other Exa key",
    };
    mockExa([systemCredential, ownCredential, otherCredential]);

    render(
      <StatefulCredentialsInput
        schema={{ ...exaSchema, refuses_platform_credentials: true }}
        initial={{
          id: systemCredential.id,
          provider: "exa",
          type: "api_key",
          title: systemCredential.title,
        }}
        onSelectionChange={onSelectionChange}
        onAutoSelect={onAutoSelect}
      />,
    );

    const picker = (await screen.findByRole("combobox", {
      name: "Select Exa credential",
    })) as HTMLSelectElement;
    await waitFor(() => expect(onAutoSelect.mock.calls).toEqual([[undefined]]));
    expect(picker.value).toBe("__none__");
    expect(onSelectionChange).not.toHaveBeenCalled();

    fireEvent.change(picker, { target: { value: otherCredential.id } });
    expect(onSelectionChange.mock.calls).toEqual([
      [
        {
          id: otherCredential.id,
          provider: "exa",
          title: otherCredential.title,
          type: otherCredential.type,
        },
      ],
    ]);
    expect(onAutoSelect).toHaveBeenCalledTimes(1);
  });

  it("stops saying so once the form around it holds another key", async () => {
    const otherCredential = {
      ...ownCredential,
      id: "other-exa",
      title: "Other Exa key",
    };
    mockExa([systemCredential, ownCredential, otherCredential]);
    const onSelectCredentials = vi.fn();
    const schema = { ...exaSchema, refuses_platform_credentials: true };

    function renderHolding(selected?: CredentialsMetaInput) {
      return (
        <CredentialsInput
          schema={schema}
          selectedCredentials={selected}
          onSelectCredentials={onSelectCredentials}
          showTitle={false}
        />
      );
    }

    const { rerender } = render(
      renderHolding({
        id: systemCredential.id,
        provider: "exa",
        type: "api_key",
        title: systemCredential.title,
      }),
    );
    await waitFor(() =>
      expect(onSelectCredentials).toHaveBeenCalledWith(undefined),
    );
    rerender(renderHolding(undefined));
    expect(
      await screen.findByText(/Choose one of your own Exa keys/),
    ).toBeDefined();

    // The form moves the field on itself, as a switch of template does
    rerender(
      renderHolding({
        id: otherCredential.id,
        provider: "exa",
        type: "api_key",
        title: otherCredential.title,
      }),
    );

    const picker = screen.getByRole("combobox", {
      name: "Select Exa credential",
    }) as HTMLSelectElement;
    await waitFor(() => expect(picker.value).toBe("other-exa"));
    expect(screen.queryByText(/can't use the platform's Exa key/)).toBeNull();

    // A later reset of the field doesn't bring the old notice back
    rerender(renderHolding(undefined));
    await waitFor(() => expect(picker.value).toBe("__none__"));
    expect(screen.queryByText(/can't use the platform's Exa key/)).toBeNull();
  });
});

describe("CredentialsInput – a removed connection", () => {
  const codexCredential = {
    id: "codex-1",
    provider: "codex",
    type: "oauth2" as const,
    title: "ChatGPT for Codex",
    scopes: [],
  };

  const deleted = {
    id: "deleted-cred",
    provider: "codex",
    type: "oauth2" as const,
    title: "Old ChatGPT connection",
  };

  function mockProvider(
    savedCredentials: CredentialsMetaResponse[],
    allProviderCredentials: CredentialsMetaResponse[] = savedCredentials,
  ) {
    mockUseCredentials.mockReturnValue(
      makeCredentialsReturn({
        provider: "codex",
        providerName: "Codex",
        schema: baseSchema,
        savedCredentials,
        allProviderCredentials,
      }),
    );
  }

  it("heals the node and reports the swap", async () => {
    // Healing is the point: reconnecting mints a new id, and adopting it is
    // what makes disconnect/reconnect just work. Refusing to adopt would force
    // a manual re-pick in the common case (same account) to warn about the
    // rare one (a different account). So heal — and say so.
    mockProvider([codexCredential]);

    render(<StatefulCredentialsInput initial={deleted} />);

    expect(
      await screen.findByText(
        /Old ChatGPT connection was removed — now using ChatGPT for Codex\./i,
      ),
    ).toBeDefined();
  });

  it("asks the user to choose when nothing is left to heal with", async () => {
    // Deleting your only connection: nothing to adopt, so say what happened
    // and ask. Previously an empty list was read as "still loading", so this
    // case was skipped entirely — a stale selection with no warning.
    mockProvider([]);

    render(<StatefulCredentialsInput initial={deleted} />);

    expect(
      await screen.findByText(
        /Old ChatGPT connection was removed\. Choose a connection/i,
      ),
    ).toBeDefined();
  });

  it("does not announce an external removal while deleting the selected credential", async () => {
    const rerenderRef: {
      current?: ReturnType<typeof render>["rerender"];
    } = {};
    let resolveDelete:
      | ((result: { deleted: true; revoked: null }) => void)
      | undefined;
    const deleteCredentials = vi.fn(async () => {
      mockProvider([]);
      if (!rerenderRef.current)
        throw new Error("expected the input to be rendered");
      rerenderRef.current(
        <StatefulCredentialsInput
          initial={{ ...codexCredential, type: "oauth2" }}
        />,
      );

      return new Promise<{ deleted: true; revoked: null }>((resolve) => {
        resolveDelete = resolve;
      });
    });
    mockUseCredentials.mockReturnValue(
      makeCredentialsReturn({
        provider: "codex",
        providerName: "Codex",
        schema: baseSchema,
        savedCredentials: [codexCredential],
        allProviderCredentials: [codexCredential],
        deleteCredentials,
      }),
    );

    const view = render(
      <StatefulCredentialsInput
        initial={{ ...codexCredential, type: "oauth2" }}
      />,
    );
    rerenderRef.current = view.rerender;

    const menuTrigger = screen
      .getAllByRole("button")
      .find((button) => button.getAttribute("aria-haspopup") === "menu");
    if (!menuTrigger) throw new Error("expected the credential actions menu");
    fireEvent.pointerDown(menuTrigger, { button: 0 });
    fireEvent.click(await screen.findByRole("menuitem", { name: "Delete" }));
    fireEvent.click(await screen.findByRole("button", { name: "Delete" }));

    await waitFor(() => expect(deleteCredentials).toHaveBeenCalled());
    await waitFor(() => expect(screen.queryByText(/was removed/i)).toBeNull());

    if (!resolveDelete) throw new Error("expected the deletion to be pending");
    resolveDelete({ deleted: true, revoked: null });
    await waitFor(() => expect(screen.queryByText(/was removed/i)).toBeNull());
  });

  it.each([
    { result: { deleted: true, revoked: false }, told: true },
    {
      result: { deleted: false, need_confirmation: true, message: "In use" },
      told: false,
    },
  ])(
    "says how to end Facebook's access only once it is deleted: $told",
    async ({ result, told }) => {
      const connection = {
        ...codexCredential,
        provider: "facebook",
        title: "Maple Florist",
      };
      const deleteCredentials = vi.fn().mockResolvedValue(result);
      mockUseCredentials.mockReturnValue(
        makeCredentialsReturn({
          provider: "facebook",
          providerName: "Facebook",
          savedCredentials: [connection],
          allProviderCredentials: [connection],
          deleteCredentials,
        }),
      );
      render(
        <StatefulCredentialsInput
          initial={{ ...connection, type: "oauth2" }}
        />,
      );

      const menuTrigger = screen
        .getAllByRole("button")
        .find((button) => button.getAttribute("aria-haspopup") === "menu");
      if (!menuTrigger) throw new Error("expected the credential actions menu");
      fireEvent.pointerDown(menuTrigger, { button: 0 });
      fireEvent.click(await screen.findByRole("menuitem", { name: "Delete" }));
      fireEvent.click(await screen.findByRole("button", { name: "Delete" }));

      if (told) {
        await waitFor(() =>
          expect(mockToast).toHaveBeenCalledWith({
            title: "Disconnected",
            description: expect.stringContaining(
              "remove it in Meta Business settings",
            ),
            duration: Infinity,
          }),
        );
      } else {
        expect(await screen.findByText("In use")).toBeDefined();
        expect(mockToast).not.toHaveBeenCalled();
      }
    },
  );

  it("stays quiet while the provider list is still loading", async () => {
    mockUseCredentials.mockReturnValue(null);

    const view = render(<StatefulCredentialsInput initial={deleted} />);

    await waitFor(() => expect(screen.queryByText(/was removed/i)).toBeNull());

    mockProvider([codexCredential]);
    view.rerender(<StatefulCredentialsInput initial={deleted} />);

    expect(
      await screen.findByText(
        /Old ChatGPT connection was removed — now using ChatGPT for Codex/i,
      ),
    ).toBeDefined();
  });

  it("says nothing when the configured connection still resolves", async () => {
    mockProvider([codexCredential]);

    render(
      <StatefulCredentialsInput
        initial={{ ...codexCredential, type: "oauth2" }}
      />,
    );

    await waitFor(() => expect(screen.queryByText(/was removed/i)).toBeNull());
  });

  it("clears an existing credential when filtering excludes it", async () => {
    const onSelectionChange = vi.fn();
    mockProvider([], [{ ...codexCredential }]);

    render(
      <StatefulCredentialsInput
        initial={{ ...codexCredential, type: "oauth2" }}
        onSelectionChange={onSelectionChange}
      />,
    );

    await waitFor(() =>
      expect(onSelectionChange).toHaveBeenCalledWith(undefined),
    );
    await waitFor(() => expect(screen.queryByText(/was removed/i)).toBeNull());
  });

  it("heals again after an auto-selected connection is itself deleted", async () => {
    // The auto-select flag latches after the first run, so without resetting it
    // the field stayed empty instead of adopting whatever remained.
    const second = {
      ...codexCredential,
      id: "codex-2",
      title: "Second ChatGPT",
    };
    mockProvider([second], [second]);

    render(
      <StatefulCredentialsInput
        initial={{ ...codexCredential, type: "oauth2" }}
      />,
    );

    expect(await screen.findByText(/now using Second ChatGPT/i)).toBeDefined();
  });

  it("still auto-selects a lone connection when nothing was configured before", async () => {
    const onSelectionChange = vi.fn();
    mockProvider([codexCredential]);

    render(<StatefulCredentialsInput onSelectionChange={onSelectionChange} />);

    await waitFor(() =>
      expect(onSelectionChange).toHaveBeenCalledWith({
        id: codexCredential.id,
        provider: codexCredential.provider,
        title: codexCredential.title,
        type: codexCredential.type,
      }),
    );
    await waitFor(() => expect(screen.queryByText(/was removed/i)).toBeNull());
  });

  it("dismisses the notice after an explicit dropdown selection", async () => {
    const replacement = {
      ...codexCredential,
      id: "codex-2",
      title: "Replacement ChatGPT",
    };
    const onSelectionChange = vi.fn();
    mockProvider([codexCredential, replacement]);

    render(
      <StatefulCredentialsInput
        initial={deleted}
        onSelectionChange={onSelectionChange}
      />,
    );

    expect(
      await screen.findByText(
        /Old ChatGPT connection was removed\. Choose a connection/i,
      ),
    ).toBeDefined();

    fireEvent.change(
      screen.getByRole("combobox", { name: /Select OpenAI credential/i }),
      { target: { value: replacement.id } },
    );

    await waitFor(() =>
      expect(onSelectionChange).toHaveBeenCalledWith({
        id: replacement.id,
        provider: replacement.provider,
        title: replacement.title,
        type: replacement.type,
      }),
    );
    await waitFor(() => expect(screen.queryByText(/was removed/i)).toBeNull());
  });

  it("names an adopted title-less credential with the existing fallback", async () => {
    mockProvider([
      {
        ...codexCredential,
        title: undefined,
      },
    ]);

    render(<StatefulCredentialsInput initial={deleted} />);

    expect(
      await screen.findByText(/now using Your OpenAI account\./i),
    ).toBeDefined();
  });

  it("dismisses the notice once OAuth reconnects the account", async () => {
    // Reconnecting is an explicit choice, same as picking from the dropdown,
    // so the notice has done its job. Only `handleCredentialSelect` used to
    // clear it, which left the warning up after the user had already fixed
    // the thing it was warning about.
    // The provider list starts empty and gains the connection when the
    // callback resolves, which is what really happens: `oAuthCallback` mints
    // the credential and refreshes the list. The builder node wires the
    // button straight to that flow (the default variant opens the connect
    // dialog instead).
    const reconnected = {
      id: "new-cred",
      provider: "codex",
      type: "oauth2" as const,
      title: "Reconnected ChatGPT",
      scopes: ["drive.file", "drive.metadata"],
    };
    const list: CredentialsMetaResponse[] = [];
    mockUseCredentials.mockReturnValue(
      makeCredentialsReturn({
        provider: "codex",
        providerName: "Codex",
        schema: baseSchema,
        savedCredentials: list,
        allProviderCredentials: list,
        oAuthCallback: vi.fn().mockImplementation(async () => {
          list.push(reconnected);
          return reconnected;
        }),
      }),
    );
    mockOpenOAuthPopup.mockReturnValue({
      promise: Promise.resolve({ code: "code-1", state: "state-xyz" }),
      cleanup: { abort: vi.fn() },
    });

    render(<StatefulCredentialsInput initial={deleted} variant="node" />);

    expect(
      await screen.findByText(
        /Old ChatGPT connection was removed\. Choose a connection/i,
      ),
    ).toBeDefined();

    fireEvent.click(
      screen.getByRole("button", { name: /sign in with chatgpt/i }),
    );

    await waitFor(() => expect(screen.queryByText(/was removed/i)).toBeNull());
  });
});

describe("CredentialsInput – a run's read-only inputs", () => {
  const mcpSchema: BlockIOCredentialsSubSchema = {
    type: "object",
    properties: {},
    credentials_provider: ["mcp"],
    credentials_types: ["oauth2"],
  };
  const runKey = {
    id: "mcp-key",
    provider: "mcp",
    type: "oauth2" as const,
    title: "My MCP server",
  };

  it("names a key the field's filters leave out instead of calling it deleted", () => {
    // A workflow whose server address comes from an upstream link: the field
    // knows no host, so the picker's own list leaves the saved key out.
    mockUseCredentials.mockReturnValue(
      makeCredentialsReturn({
        provider: "mcp",
        providerName: "MCP",
        schema: mcpSchema,
        savedCredentials: [],
        allProviderCredentials: [runKey],
      }),
    );

    render(
      <CredentialsInput
        schema={mcpSchema}
        selectedCredentials={{
          id: runKey.id,
          provider: "mcp",
          type: "oauth2",
          title: runKey.title,
        }}
        onSelectCredentials={vi.fn()}
        readOnly
        showTitle={false}
      />,
    );

    expect(screen.getByText("My MCP server")).toBeDefined();
    expect(screen.queryByText(/\(deleted\)/)).toBeNull();
  });
});

describe("CredentialsInput default variant", () => {
  it("opens the unified connect dialog instead of the per-type action flow", async () => {
    mockUseCredentials.mockReturnValue(makeCredentialsReturn());
    const backendAPI = makeBackendAPI();
    mockUseBackendAPI.mockReturnValue(backendAPI);

    render(
      <CredentialsInput
        schema={baseSchema}
        selectedCredentials={undefined}
        onSelectCredentials={vi.fn()}
      />,
    );

    fireEvent.click(
      await screen.findByRole("button", { name: /add account/i }),
    );

    expect(await screen.findByText(/^Connect AutoGPT to/)).toBeDefined();
    expect(backendAPI.oAuthLogin).not.toHaveBeenCalled();
    expect(mockOpenOAuthPopup).not.toHaveBeenCalled();
  });
});
