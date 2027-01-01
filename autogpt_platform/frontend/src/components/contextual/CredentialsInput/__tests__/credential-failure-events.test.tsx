import {
  render,
  screen,
  cleanup,
  fireEvent,
  waitFor,
} from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BlockIOCredentialsSubSchema } from "@/lib/autogpt-server-api";
import React from "react";
import { CredentialsInput } from "../CredentialsInput";

const capture = vi.hoisted(() => vi.fn());
vi.mock("posthog-js", () => ({ default: { capture } }));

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

import { toast } from "@/components/molecules/Toast/use-toast";
import useCredentials from "@/hooks/useCredentials";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { useBackendAPI } from "@/lib/autogpt-server-api/context";
import {
  openOAuthPopup,
  OAUTH_ERROR_FLOW_CANCELED,
  OAUTH_ERROR_FLOW_TIMED_OUT,
  OAUTH_ERROR_POPUP_BLOCKED_NO_TAB,
  OAUTH_ERROR_WINDOW_CLOSED,
} from "@/lib/oauth-popup";

const mockUseCredentials = useCredentials as unknown as ReturnType<
  typeof vi.fn
>;
const mockUseBackendAPI = useBackendAPI as unknown as ReturnType<typeof vi.fn>;
const mockOpenOAuthPopup = openOAuthPopup as unknown as ReturnType<
  typeof vi.fn
>;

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

function renderCard({ onSelectCredentials = vi.fn() } = {}) {
  render(
    <CredentialsInput
      schema={schema}
      onSelectCredentials={onSelectCredentials}
      showTitle
      variant="node"
    />,
  );
  fireEvent.click(screen.getByRole("button", { name: /add account/i }));
}

// A promise rejected at construction is unhandled until the flow reaches
// its await, which vitest reports as an error.
function rejectLater(message: string) {
  return new Promise<never>((_resolve, reject) =>
    setTimeout(() => reject(new Error(message)), 0),
  );
}

function capturedFailures() {
  return capture.mock.calls.filter(([event]) =>
    String(event).startsWith("credential_"),
  );
}

beforeEach(() => {
  vi.clearAllMocks();
  mockUseBackendAPI.mockReturnValue({
    oAuthLogin: vi.fn().mockResolvedValue({
      login_url: "https://accounts.google.com/o/oauth2/auth",
      state_token: "state-xyz",
    }),
    onWebSocketMessage: vi.fn().mockReturnValue(() => {}),
    connectWebSocket: vi.fn().mockResolvedValue(undefined),
    sendWebSocketMessage: vi.fn(),
  });
  mockUseCredentials.mockReturnValue(makeCredentialsReturn());
});

afterEach(() => {
  cleanup();
});

describe("credential connect failures the card reports instead of throwing", () => {
  it("counts a blocked popup whose new-tab fallback was blocked too", async () => {
    mockOpenOAuthPopup.mockReturnValue({
      promise: rejectLater(OAUTH_ERROR_POPUP_BLOCKED_NO_TAB),
      cleanup: { abort: vi.fn() },
      popupBlocked: true,
      fallbackBlocked: true,
    });

    renderCard();

    await waitFor(() =>
      expect(capture).toHaveBeenCalledWith("credential_oauth_popup_blocked", {
        failure_class: "class_05_browser_channel_broken",
        provider: "google",
      }),
    );
  });

  it("counts a flow that ran out of time", async () => {
    mockOpenOAuthPopup.mockReturnValue({
      promise: rejectLater(OAUTH_ERROR_FLOW_TIMED_OUT),
      cleanup: { abort: vi.fn() },
      popupBlocked: false,
      fallbackBlocked: false,
    });

    renderCard();

    await waitFor(() =>
      expect(capture).toHaveBeenCalledWith("credential_oauth_flow_timed_out", {
        failure_class: "class_05_browser_channel_broken",
        provider: "google",
      }),
    );
    expect(toast).toHaveBeenCalledWith({
      title: "The Google sign-in wasn't finished in time",
      description: "Nothing changed. Try again whenever you like.",
      duration: Infinity,
      replaceKey: "sign-in-failure",
    });
  });

  it.each([
    ["says in a message", "was closed", OAUTH_ERROR_WINDOW_CLOSED, 1],
    ["says nothing", "was canceled here", OAUTH_ERROR_FLOW_CANCELED, 0],
  ])("%s when the sign-in %s", async (_, __, reason, messages) => {
    const promise = rejectLater(reason);
    mockOpenOAuthPopup.mockReturnValue({
      promise,
      cleanup: { abort: vi.fn() },
      popupBlocked: false,
      fallbackBlocked: false,
    });

    renderCard();
    await waitFor(() => expect(mockOpenOAuthPopup).toHaveBeenCalled());
    await expect(promise).rejects.toThrow();
    // Once it is over, the window that waits for it goes.
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    await waitFor(() => expect(toast).toHaveBeenCalledTimes(messages));

    if (messages)
      expect(toast).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "The Google sign-in wasn't finished",
        }),
      );
    expect(screen.queryByText(/sign-in (wasn't|didn't)/)).toBeNull();
    expect(capture).not.toHaveBeenCalled();
  });

  it("counts a credential stored with narrower scopes than the card requires", async () => {
    mockUseCredentials.mockReturnValue(
      makeCredentialsReturn({
        oAuthCallback: vi.fn().mockResolvedValue({
          id: "new-cred",
          type: "oauth2",
          title: "Connected Google",
          provider: "google",
          scopes: ["drive.file"],
        }),
      }),
    );
    mockOpenOAuthPopup.mockReturnValue({
      promise: Promise.resolve({ code: "code-1", state: "state-xyz" }),
      cleanup: { abort: vi.fn() },
      popupBlocked: false,
      fallbackBlocked: false,
    });

    renderCard();

    await waitFor(() =>
      expect(capture).toHaveBeenCalledWith(
        "credential_scope_shortfall_blocked_selection",
        {
          failure_class: "class_08_scopes_too_narrow",
          provider: "google",
        },
      ),
    );
  });

  it("names the missing scope and does not select a reconnect that came back just as narrow", async () => {
    const onSelectCredentials = vi.fn();
    mockUseCredentials.mockReturnValue(
      makeCredentialsReturn({
        oAuthCallback: vi.fn().mockResolvedValue({
          id: "same-narrow-cred",
          type: "oauth2",
          title: "Connected Google",
          provider: "google",
          scopes: ["drive.file"],
        }),
      }),
    );
    mockOpenOAuthPopup.mockReturnValue({
      promise: Promise.resolve({ code: "code-1", state: "state-xyz" }),
      cleanup: { abort: vi.fn() },
      popupBlocked: false,
      fallbackBlocked: false,
    });

    renderCard({ onSelectCredentials });

    expect(
      await screen.findByText(
        /the permission drive\.metadata was not granted\. Reconnect and approve it/i,
      ),
    ).toBeDefined();
    expect(onSelectCredentials).not.toHaveBeenCalledWith(
      expect.objectContaining({ id: "same-narrow-cred" }),
    );
  });

  it("points a missing plan to the plans and counts no failed connection", async () => {
    mockUseBackendAPI.mockReturnValue({
      oAuthLogin: vi.fn(
        () =>
          new Promise<never>((_resolve, reject) =>
            setTimeout(
              () =>
                reject(new ApiError("A subscription is required.", 402, null)),
              0,
            ),
          ),
      ),
      onWebSocketMessage: vi.fn().mockReturnValue(() => {}),
      connectWebSocket: vi.fn().mockResolvedValue(undefined),
      sendWebSocketMessage: vi.fn(),
    });

    renderCard();

    await waitFor(() =>
      expect(toast).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Connecting a service needs an active plan",
        }),
      ),
    );
    expect(mockOpenOAuthPopup).not.toHaveBeenCalled();
    expect(screen.queryByText(/OAuth error/)).toBeNull();
    expect(capturedFailures()).toHaveLength(0);
  });

  it("counts nothing when the sign-in completes with the scopes it asked for", async () => {
    mockOpenOAuthPopup.mockReturnValue({
      promise: Promise.resolve({ code: "code-1", state: "state-xyz" }),
      cleanup: { abort: vi.fn() },
      popupBlocked: false,
      fallbackBlocked: false,
    });

    renderCard();

    await waitFor(() =>
      expect(
        mockUseCredentials.mock.results[0].value.oAuthCallback,
      ).toHaveBeenCalled(),
    );
    expect(capturedFailures()).toHaveLength(0);
  });
});
