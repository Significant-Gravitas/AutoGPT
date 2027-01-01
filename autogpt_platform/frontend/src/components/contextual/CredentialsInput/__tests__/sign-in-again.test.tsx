import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { Toaster } from "@/components/molecules/Toast/toaster";
import useCredentials from "@/hooks/useCredentials";
import type { BlockIOCredentialsSubSchema } from "@/lib/autogpt-server-api";
import { useBackendAPI } from "@/lib/autogpt-server-api/context";
import { OAUTH_ERROR_FLOW_TIMED_OUT, openOAuthPopup } from "@/lib/oauth-popup";
import { CredentialsActionsContext } from "@/providers/agent-credentials/credentials-provider";
import {
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";

import { CredentialsInput } from "../CredentialsInput";

vi.mock("@/hooks/useCredentials", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/hooks/useCredentials")>()),
  default: vi.fn(),
}));
vi.mock("@/lib/autogpt-server-api/context", () => ({
  useBackendAPI: vi.fn(),
  BackendAPIProvider: ({ children }: { children: React.ReactNode }) => children,
}));
vi.mock("@/lib/oauth-popup", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/oauth-popup")>()),
  openOAuthPopup: vi.fn(),
  preOpenOAuthPopup: vi.fn(() => null),
}));

const schema: BlockIOCredentialsSubSchema = {
  type: "object",
  properties: {},
  credentials_provider: ["google"],
  credentials_types: ["oauth2"],
  credentials_scopes: ["drive.file", "drive.metadata"],
};

function makeCredentialsReturn(overrides: Record<string, unknown> = {}) {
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
    schema,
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

const LATE = "The Google sign-in wasn't finished in time";

/** What the sign-in window gives once `openOAuthPopup` has opened it. */
function windowGives(promise: () => Promise<{ code: string; state: string }>) {
  vi.mocked(openOAuthPopup).mockImplementationOnce(() => ({
    promise: promise(),
    cleanup: { abort: vi.fn(), signal: new AbortController().signal },
    popupBlocked: false,
    fallbackBlocked: false,
  }));
}

function signIn() {
  fireEvent.click(screen.getByRole("button", { name: /add account/i }));
}

beforeEach(() => {
  vi.mocked(useBackendAPI).mockReturnValue({
    oAuthLogin: vi.fn().mockResolvedValue({
      login_url: "https://accounts.google.com/o/oauth2/auth",
      state_token: "state-xyz",
    }),
    onWebSocketMessage: vi.fn().mockReturnValue(() => {}),
    connectWebSocket: vi.fn().mockResolvedValue(undefined),
    sendWebSocketMessage: vi.fn(),
  } as never);
  vi.mocked(useCredentials).mockReturnValue(makeCredentialsReturn() as never);
});

afterEach(() => {
  vi.clearAllMocks();
});

it("says that no sign-in came in time only until another try connects", async () => {
  const onSelectCredentials = vi.fn();
  render(
    <>
      <CredentialsInput
        schema={schema}
        onSelectCredentials={onSelectCredentials}
        showTitle
        variant="node"
      />
      <Toaster />
    </>,
  );
  windowGives(() => Promise.reject(new Error(OAUTH_ERROR_FLOW_TIMED_OUT)));
  signIn();
  await screen.findByText(LATE);

  windowGives(() => Promise.resolve({ code: "code", state: "state-xyz" }));
  signIn();
  await waitFor(() => expect(onSelectCredentials).toHaveBeenCalled());
  await waitFor(() => expect(screen.queryByText(LATE)).toBeNull());
});

it.each([
  [
    "its answer got lost",
    new TypeError("Failed to fetch"),
    "We don't know whether Google is connected now. The answer got lost. Look for it in your connections before you try again.",
    1,
  ],
  [
    "it refused",
    Object.assign(new Error("Not this one."), { status: 400 }),
    "The Google sign-in didn't work. Not this one.",
    0,
  ],
])(
  "says what it knows once our server was told: %s",
  async (_, error, line, readAgain) => {
    vi.mocked(useCredentials).mockReturnValue(
      makeCredentialsReturn({
        oAuthCallback: vi.fn().mockRejectedValue(error),
      }) as never,
    );
    const reload = vi.fn();
    render(
      <CredentialsActionsContext.Provider value={{ reload, upsert: vi.fn() }}>
        <CredentialsInput
          schema={schema}
          onSelectCredentials={vi.fn()}
          showTitle
          variant="node"
        />
      </CredentialsActionsContext.Provider>,
    );
    windowGives(() => Promise.resolve({ code: "a-code", state: "state-xyz" }));
    signIn();
    expect(await screen.findByText(line)).toBeDefined();
    expect(reload).toHaveBeenCalledTimes(readAgain);
  },
);
