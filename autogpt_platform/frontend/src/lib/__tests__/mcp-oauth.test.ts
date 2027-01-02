import { beforeEach, describe, expect, it, vi } from "vitest";
import { useOrgTeamStore } from "@/services/org-team/store";
import { NOT_APPROVED_YET, NO_OAUTH_CODE, connectMCPOAuth } from "../mcp-oauth";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { OAuthCallbackError } from "../oauth-callback";
import {
  OAUTH_ERROR_FLOW_CANCELED,
  OAUTH_ERROR_FLOW_TIMED_OUT,
  OAUTH_ERROR_WINDOW_CLOSED,
  openOAuthPopup,
  preOpenOAuthPopup,
} from "../oauth-popup";
import { signInFailure } from "../sign-in-failure";
import {
  postV2InitiateOauthLoginForAnMcpServer,
  postV2ExchangeOauthCodeForMcpTokens,
} from "@/app/api/__generated__/endpoints/mcp/mcp";

vi.mock("@/app/api/__generated__/endpoints/mcp/mcp", () => ({
  postV2InitiateOauthLoginForAnMcpServer: vi.fn(),
  postV2ExchangeOauthCodeForMcpTokens: vi.fn(),
}));
vi.mock("../oauth-popup", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../oauth-popup")>()),
  preOpenOAuthPopup: vi.fn(),
  openOAuthPopup: vi.fn(),
}));

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

const login = {
  status: 200 as const,
  data: { login_url: "https://login.example.com", state_token: "state" },
  headers: new Headers(),
};

describe("MCP OAuth attempt ownership", () => {
  beforeEach(() => {
    vi.resetAllMocks();
  });

  it("closes a canceled initiation and ignores its late response", async () => {
    const pending = deferred<typeof login>();
    const popup = { closed: false, close: vi.fn() };
    vi.mocked(preOpenOAuthPopup).mockReturnValue(popup as unknown as Window);
    vi.mocked(postV2InitiateOauthLoginForAnMcpServer).mockReturnValue(
      pending.promise,
    );
    const controller = new AbortController();
    const result = connectMCPOAuth({
      serverURL: "https://mcp.example.com",
      signal: controller.signal,
    });
    const rejected = expect(result).rejects.toMatchObject({
      name: "AbortError",
    });

    controller.abort();
    expect(popup.close).toHaveBeenCalledOnce();
    pending.resolve(login);
    await rejected;

    expect(openOAuthPopup).not.toHaveBeenCalled();
    expect(postV2ExchangeOauthCodeForMcpTokens).not.toHaveBeenCalled();
    expect(popup.close).toHaveBeenCalledOnce();
  });

  it("does not reopen a blank window the user already closed", async () => {
    const pending = deferred<typeof login>();
    const popup = { closed: false, close: vi.fn() };
    vi.mocked(preOpenOAuthPopup).mockReturnValue(popup as unknown as Window);
    vi.mocked(postV2InitiateOauthLoginForAnMcpServer).mockReturnValue(
      pending.promise,
    );
    const result = connectMCPOAuth({
      serverURL: "https://mcp.example.com",
      signal: new AbortController().signal,
    });
    const rejected = expect(result).rejects.toThrow(
      "Sign-in window was closed",
    );
    popup.closed = true;
    pending.resolve(login);
    await rejected;
    expect(openOAuthPopup).not.toHaveBeenCalled();
  });

  it("rejects a late exchange result after cancellation", async () => {
    const pending = deferred<CredentialsMetaResponse>();
    const exchange = vi.fn(() => pending.promise);
    vi.mocked(postV2InitiateOauthLoginForAnMcpServer).mockResolvedValue(login);
    vi.mocked(preOpenOAuthPopup).mockReturnValue(null);
    vi.mocked(openOAuthPopup).mockReturnValue({
      promise: Promise.resolve({ code: "code", state: "state" }),
      cleanup: { abort: vi.fn(), signal: new AbortController().signal },
      popupBlocked: false,
      fallbackBlocked: false,
    });
    const controller = new AbortController();
    const result = connectMCPOAuth({
      serverURL: "https://mcp.example.com",
      signal: controller.signal,
      exchange,
    });
    const rejected = expect(result).rejects.toMatchObject({
      name: "AbortError",
    });
    await vi.waitFor(() => expect(exchange).toHaveBeenCalledOnce());
    controller.abort();
    pending.resolve({
      id: "credential",
      provider: "mcp",
      type: "oauth2",
      title: null,
      scopes: null,
      username: null,
    });
    await rejected;
  });
});

it("pins OAuth exchange to the initiating organization after a switch", async () => {
  vi.resetAllMocks();
  useOrgTeamStore.setState({ activeOrgID: "org-a", activeTeamID: null });
  const pending = deferred<{ code: string; state: string }>();
  vi.mocked(preOpenOAuthPopup).mockReturnValue(null);
  vi.mocked(postV2InitiateOauthLoginForAnMcpServer).mockResolvedValue(login);
  vi.mocked(openOAuthPopup).mockReturnValue({
    promise: pending.promise,
    cleanup: { abort: vi.fn(), signal: new AbortController().signal },
    popupBlocked: false,
    fallbackBlocked: false,
  });
  vi.mocked(postV2ExchangeOauthCodeForMcpTokens).mockResolvedValue({
    status: 200,
    data: {
      id: "credential",
      provider: "mcp",
      type: "oauth2",
      title: null,
      scopes: null,
      username: null,
    },
    headers: new Headers(),
  });
  const result = connectMCPOAuth({
    serverURL: "https://mcp.example.com",
    signal: new AbortController().signal,
  });
  await vi.waitFor(() => expect(openOAuthPopup).toHaveBeenCalledOnce());
  useOrgTeamStore.setState({ activeOrgID: "org-b" });
  pending.resolve({ code: "code", state: "state" });
  await result;
  const request = vi.mocked(postV2ExchangeOauthCodeForMcpTokens).mock
    .calls[0][1];
  expect(new Headers(request?.headers).get("X-Org-Id")).toBe("org-a");
  useOrgTeamStore.setState({ activeOrgID: null });
});

describe("a sign-in that names AutoGPT by its client metadata document", () => {
  function signInEndingWith(error: unknown, usesDocument = true) {
    vi.resetAllMocks();
    vi.mocked(preOpenOAuthPopup).mockReturnValue(null);
    vi.mocked(postV2InitiateOauthLoginForAnMcpServer).mockResolvedValue({
      ...login,
      data: { ...login.data, uses_client_metadata_document: usesDocument },
    });
    vi.mocked(openOAuthPopup).mockImplementation(() => ({
      promise: Promise.reject(error),
      cleanup: { abort: vi.fn(), signal: new AbortController().signal },
      popupBlocked: false,
      fallbackBlocked: false,
    }));
    return connectMCPOAuth({
      serverURL: "https://mcp.vendor.example/mcp",
      signal: new AbortController().signal,
    });
  }

  it("explains an error sent back with no reason as the server not having approved AutoGPT", async () => {
    const failure = await signInEndingWith(
      new OAuthCallbackError("failed", null),
    ).catch((e: unknown) => e);

    expect(failure).toBeInstanceOf(OAuthCallbackError);
    expect(signInFailure(failure, "mcp.vendor.example")).toMatchObject({
      title: "The mcp.vendor.example sign-in didn't work",
      description: NOT_APPROVED_YET,
      variant: "destructive",
    });
  });

  it.each([
    [
      "a closed window",
      new Error(OAUTH_ERROR_WINDOW_CLOSED),
      "The mcp.vendor.example sign-in wasn't finished",
    ],
    [
      "a window left open",
      new Error(OAUTH_ERROR_FLOW_TIMED_OUT),
      "The mcp.vendor.example sign-in wasn't finished in time",
    ],
  ])(
    "leaves %s an unfinished sign-in, said plainly",
    async (_, error, title) => {
      const failure = await signInEndingWith(error).catch((e: unknown) => e);

      expect(failure).toBe(error);
      const said = signInFailure(failure, "mcp.vendor.example");
      expect(said).toMatchObject({ title });
      expect(said?.variant).toBeUndefined();
      expect(said?.description).not.toContain("approved AutoGPT");
    },
  );

  it.each([
    ["a cancel", new OAuthCallbackError("canceled", null)],
    // The service's own "this account can't sign in here", with its advice.
    ["an account the service refused", new OAuthCallbackError("refused", null)],
    [
      "an error that says why",
      new OAuthCallbackError("failed", "Your workspace has MCP turned off."),
    ],
  ])("leaves %s as it was", async (_, error) => {
    await expect(signInEndingWith(error)).rejects.toBe(error);
  });

  it("leaves failures that say nothing about the server as they were", async () => {
    const aborted = new Error(OAUTH_ERROR_FLOW_CANCELED);

    await expect(signInEndingWith(aborted)).rejects.toBe(aborted);
  });

  it.each([
    [
      "an error sent back with no reason",
      new OAuthCallbackError("failed", null),
    ],
    ["a closed window", new Error(OAUTH_ERROR_WINDOW_CLOSED)],
  ])(
    "says nothing of approval for %s in any other sign-in",
    async (_, error) => {
      await expect(signInEndingWith(error, false)).rejects.toBe(error);
    },
  );
});

describe("a server that turns AutoGPT away at its token endpoint", () => {
  const REFUSAL = {
    detail: {
      code: NO_OAUTH_CODE,
      message:
        "mcp.vendor.example hasn't approved AutoGPT yet, so it refused the sign-in and nothing changed. You may need to provide an auth credential manually.",
    },
  };

  function signedIn() {
    vi.resetAllMocks();
    vi.mocked(preOpenOAuthPopup).mockReturnValue(null);
    vi.mocked(postV2InitiateOauthLoginForAnMcpServer).mockResolvedValue(login);
    vi.mocked(openOAuthPopup).mockReturnValue({
      promise: Promise.resolve({ code: "code", state: "state" }),
      cleanup: { abort: vi.fn(), signal: new AbortController().signal },
      popupBlocked: false,
      fallbackBlocked: false,
    });
  }

  it("is answered as a server with no OAuth, so the token form is offered", async () => {
    signedIn();
    vi.mocked(postV2ExchangeOauthCodeForMcpTokens).mockResolvedValue({
      status: 400,
      data: REFUSAL,
      headers: new Headers(),
    } as unknown as Awaited<
      ReturnType<typeof postV2ExchangeOauthCodeForMcpTokens>
    >);

    const result = await connectMCPOAuth({
      serverURL: "https://mcp.vendor.example/mcp",
      signal: new AbortController().signal,
    });

    expect(result).toEqual({
      reason: REFUSAL.detail.message,
      noOAuth: true,
    });
  });

  it("is answered the same through a caller's own exchange", async () => {
    signedIn();
    // The credentials provider throws the answer's body.
    const exchange = vi.fn().mockRejectedValue(REFUSAL);

    const result = await connectMCPOAuth({
      serverURL: "https://mcp.vendor.example/mcp",
      signal: new AbortController().signal,
      exchange,
    });

    expect(result).toEqual({
      reason: REFUSAL.detail.message,
      noOAuth: true,
    });
  });

  it("leaves every other failed exchange as an error", async () => {
    signedIn();
    const failure = { detail: "We couldn't finish the sign-in." };
    const exchange = vi.fn().mockRejectedValue(failure);

    await expect(
      connectMCPOAuth({
        serverURL: "https://mcp.vendor.example/mcp",
        signal: new AbortController().signal,
        exchange,
      }),
    ).rejects.toBe(failure);
  });
});
