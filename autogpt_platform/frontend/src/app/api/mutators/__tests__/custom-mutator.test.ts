import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@/lib/impersonation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/impersonation")>()),
  getSystemHeaders: vi.fn(),
}));

vi.mock("@/services/environment", () => ({
  environment: {
    isClientSide: vi.fn(),
    isServerSide: vi.fn(),
    getAGPTServerBaseUrl: vi.fn(() => "http://localhost:8006"),
    getCookiebotCBID: vi.fn(() => ""),
  },
}));

vi.mock("@/lib/autogpt-server-api/helpers", () => {
  class ApiError extends Error {
    constructor(
      message: string,
      public status: number,
      public data: unknown,
    ) {
      super(message);
    }
  }
  return {
    ApiError,
    AuthTokenUnavailableError: class AuthTokenUnavailableError extends ApiError {
      constructor() {
        super("Could not verify your sign-in", 503, {
          code: "auth_token_unavailable",
        });
      }
    },
    createRequestHeaders: vi.fn(() => ({})),
    getServerAuthToken: vi.fn(),
  };
});

vi.mock("@/services/analytics/posthog-request-context", () => ({
  getPostHogSessionHeader: vi.fn(() => ({})),
}));

vi.mock("@sentry/nextjs", () => ({
  getTraceData: vi.fn(() => ({})),
  captureMessage: vi.fn(),
  addBreadcrumb: vi.fn(),
}));

import { customMutator } from "../custom-mutator";
import {
  AuthTokenUnavailableError,
  getServerAuthToken,
} from "@/lib/autogpt-server-api/helpers";
import { getSystemHeaders } from "@/lib/impersonation";
import { environment } from "@/services/environment";
import { IMPERSONATION_HEADER_NAME } from "@/lib/constants";
import { ORG_HEADER_NAME, TEAM_HEADER_NAME } from "@/services/org-team/headers";
import { useOrgTeamStore } from "@/services/org-team/store";
import * as Sentry from "@sentry/nextjs";
import { getPostHogSessionHeader } from "@/services/analytics/posthog-request-context";

const validateSession = vi.hoisted(() => vi.fn().mockResolvedValue(true));

vi.mock("@/lib/auth/hooks/useAuthStore", () => ({
  useAuthStore: { getState: () => ({ validateSession }) },
}));

const mockIsClientSide = vi.mocked(environment.isClientSide);
const mockGetSystemHeaders = vi.mocked(getSystemHeaders);
const mockGetTraceData = vi.mocked(Sentry.getTraceData);

// A JSON response as fetch returns it, new for every request since a body
// can be read only once.
function jsonResponse(
  body: unknown,
  init: { status?: number; statusText?: string } = {},
) {
  return new Response(JSON.stringify(body), {
    ...init,
    headers: { "content-type": "application/json" },
  });
}

describe("customMutator — impersonation header", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockIsClientSide.mockReturnValue(true);
    mockGetSystemHeaders.mockReturnValue({});
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => jsonResponse({})),
    );
  });

  it("adds impersonation header when impersonation is active", async () => {
    mockGetSystemHeaders.mockReturnValue({
      [IMPERSONATION_HEADER_NAME]: "impersonated-user-abc",
    });

    await customMutator("/test", { method: "GET" });

    const fetchCall = vi.mocked(fetch).mock.calls[0];
    const headers = fetchCall[1]?.headers as Record<string, string>;
    expect(headers[IMPERSONATION_HEADER_NAME]).toBe("impersonated-user-abc");
  });

  it("names the browser's PostHog session", async () => {
    vi.mocked(getPostHogSessionHeader).mockReturnValueOnce({
      "X-PostHog-Session-Id": "posthog-session-1",
    });

    await customMutator("/test", { method: "GET" });

    const headers = vi.mocked(fetch).mock.calls[0][1]?.headers as Record<
      string,
      string
    >;
    expect(headers["X-PostHog-Session-Id"]).toBe("posthog-session-1");
  });

  it("does not add impersonation header when no impersonation active", async () => {
    mockGetSystemHeaders.mockReturnValue({});

    await customMutator("/test", { method: "GET" });

    const fetchCall = vi.mocked(fetch).mock.calls[0];
    const headers = fetchCall[1]?.headers as Record<string, string>;
    expect(headers[IMPERSONATION_HEADER_NAME]).toBeUndefined();
  });

  it("routes browser requests through the same-origin API proxy", async () => {
    await customMutator("/test", { method: "GET" });

    expect(fetch).toHaveBeenCalledWith("/api/proxy/test", expect.any(Object));
  });

  it("coexists with pre-existing caller-supplied headers without overwriting them", async () => {
    mockGetSystemHeaders.mockReturnValue({
      [IMPERSONATION_HEADER_NAME]: "impersonated-user-abc",
    });

    await customMutator("/test", {
      method: "GET",
      headers: { "X-Custom-Header": "custom-value" },
    });

    const fetchCall = vi.mocked(fetch).mock.calls[0];
    const headers = fetchCall[1]?.headers as Record<string, string>;
    expect(headers[IMPERSONATION_HEADER_NAME]).toBe("impersonated-user-abc");
    expect(headers["X-Custom-Header"]).toBe("custom-value");
  });
});

describe("customMutator — Sentry trace propagation", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockIsClientSide.mockReturnValue(true);
    mockGetSystemHeaders.mockReturnValue({});
    mockGetTraceData.mockReturnValue({});
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => jsonResponse({})),
    );
  });

  it("attaches sentry-trace and baggage headers from Sentry trace data on client-side", async () => {
    mockGetTraceData.mockReturnValue({
      "sentry-trace": "0123456789abcdef0123456789abcdef-0123456789abcdef-1",
      baggage: "sentry-environment=local,sentry-public_key=abc",
    });

    await customMutator("/test", { method: "GET" });

    const fetchCall = vi.mocked(fetch).mock.calls[0];
    const headers = fetchCall[1]?.headers as Record<string, string>;
    expect(headers["sentry-trace"]).toBe(
      "0123456789abcdef0123456789abcdef-0123456789abcdef-1",
    );
    expect(headers["baggage"]).toBe(
      "sentry-environment=local,sentry-public_key=abc",
    );
  });

  it("omits sentry-trace headers when Sentry has no active trace", async () => {
    mockGetTraceData.mockReturnValue({});

    await customMutator("/test", { method: "GET" });

    const fetchCall = vi.mocked(fetch).mock.calls[0];
    const headers = fetchCall[1]?.headers as Record<string, string>;
    expect(headers["sentry-trace"]).toBeUndefined();
    expect(headers["baggage"]).toBeUndefined();
  });

  it("does not attach Sentry trace headers on server-side", async () => {
    mockIsClientSide.mockReturnValue(false);
    mockGetTraceData.mockReturnValue({
      "sentry-trace": "should-not-appear",
    });

    await customMutator("/test", { method: "GET" });

    expect(mockGetTraceData).not.toHaveBeenCalled();
  });

  it("skips non-string values returned by Sentry.getTraceData", async () => {
    // Simulate a non-string slipping into the trace-data object
    mockGetTraceData.mockReturnValue({
      "sentry-trace": "real-trace",
      "sentry-sampled": 1,
    } as unknown as ReturnType<typeof Sentry.getTraceData>);

    await customMutator("/test", { method: "GET" });

    const fetchCall = vi.mocked(fetch).mock.calls[0];
    const headers = fetchCall[1]?.headers as Record<string, string>;
    expect(headers["sentry-trace"]).toBe("real-trace");
    expect(headers["sentry-sampled"]).toBeUndefined();
  });

  it("falls back to an empty object when Sentry.getTraceData is undefined", async () => {
    // Simulate an older @sentry/nextjs build where getTraceData isn't exported
    (Sentry as { getTraceData?: unknown }).getTraceData =
      undefined as unknown as typeof Sentry.getTraceData;

    await customMutator("/test", { method: "GET" });

    const fetchCall = vi.mocked(fetch).mock.calls[0];
    const headers = fetchCall[1]?.headers as Record<string, string>;
    expect(headers["sentry-trace"]).toBeUndefined();
    expect(headers["baggage"]).toBeUndefined();

    // Restore for subsequent tests
    (Sentry as { getTraceData?: unknown }).getTraceData = mockGetTraceData;
  });
});

describe("customMutator — response body handling", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockIsClientSide.mockReturnValue(true);
    mockGetSystemHeaders.mockReturnValue({});
    mockGetTraceData.mockReturnValue({});
  });

  it("returns null data for 204 No Content even when Content-Type is application/json", async () => {
    // FastAPI sets Content-Type: application/json on 204 by default; the proxy
    // forwards it. Calling .json() on the empty body would throw — verify we
    // short-circuit and return null instead.
    const jsonSpy = vi.fn();
    const textSpy = vi.fn();
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        status: 204,
        headers: new Headers({ "content-type": "application/json" }),
        json: jsonSpy,
        text: textSpy,
      }),
    );

    const result = await customMutator<{
      data: unknown;
      status: number;
      headers: Headers;
    }>("/api/executions/abc", { method: "DELETE" });

    expect(result.status).toBe(204);
    expect(result.data).toBeNull();
    expect(jsonSpy).not.toHaveBeenCalled();
    expect(textSpy).not.toHaveBeenCalled();
  });

  it("returns null data when Content-Length is 0", async () => {
    const jsonSpy = vi.fn();
    const textSpy = vi.fn();
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        status: 200,
        headers: new Headers({
          "content-type": "application/json",
          "content-length": "0",
        }),
        json: jsonSpy,
        text: textSpy,
      }),
    );

    const result = await customMutator<{
      data: unknown;
      status: number;
      headers: Headers;
    }>("/api/foo", { method: "DELETE" });

    expect(result.data).toBeNull();
    expect(jsonSpy).not.toHaveBeenCalled();
    expect(textSpy).not.toHaveBeenCalled();
  });

  it("still parses JSON body for non-empty 200 responses", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => jsonResponse({ ok: true })),
    );

    const result = await customMutator<{
      data: unknown;
      status: number;
      headers: Headers;
    }>("/api/foo", { method: "GET" });

    expect(result.data).toEqual({ ok: true });
  });

  it("keeps every digit of an integer beyond 2^53, and other numbers as numbers", async () => {
    // As the backend writes it: a JavaScript literal would already be rounded.
    vi.stubGlobal(
      "fetch",
      vi.fn(
        async () =>
          new Response(
            '{"inputs":{"n":9007199254740993},"outputs":{"out":[-9223372036854775808,42,1.5]}}',
            { headers: { "content-type": "application/json" } },
          ),
      ),
    );

    const result = await customMutator<{
      data: unknown;
      status: number;
      headers: Headers;
    }>("/api/graphs/graph-1/executions/run-1", { method: "GET" });

    expect(result.data).toEqual({
      inputs: { n: "9007199254740993" },
      outputs: { out: ["-9223372036854775808", 42, 1.5] },
    });
  });

  it.each([
    "image/jpeg",
    "image/png",
    "image/gif",
    "image/webp",
    "video/mp4",
    "video/webm",
    "application/pdf",
  ])("preserves %s bytes as a Blob", async (contentType) => {
    const bytes = new Uint8Array([0, 255, 128, 10, 42]);
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(bytes, {
          headers: { "content-type": contentType },
        }),
      ),
    );

    const result = await customMutator<{
      data: Blob;
      status: number;
      headers: Headers;
    }>("/api/store/media/user/images/image.png", { method: "GET" });

    expect(result.data).toBeInstanceOf(Blob);
    expect(new Uint8Array(await result.data.arrayBuffer())).toEqual(bytes);
    expect(result.data.type).toBe(contentType);
  });
});

describe("customMutator validation errors", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockIsClientSide.mockReturnValue(true);
    mockGetSystemHeaders.mockReturnValue({});
    mockGetTraceData.mockReturnValue({});
  });

  it.each([
    [
      {
        detail: [
          { msg: "Field required", loc: ["body", "name"] },
          { msg: "Invalid value" },
        ],
      },
      "Field required; Invalid value",
    ],
    [{ detail: "Not allowed" }, "Not allowed"],
    [{ detail: { reason: "Invalid input" } }, '{"reason":"Invalid input"}'],
    [
      {
        detail: {
          type: "validation_error",
          message: "Agent Output › Name: This field is required",
          node_errors: { "node-1": { name: "This field is required" } },
        },
      },
      "Agent Output › Name: This field is required",
    ],
    [
      { detail: [{ reason: "Invalid input" }, null] },
      '{"reason":"Invalid input"}; null',
    ],
    [{ detail: null, message: "Fallback message" }, "Fallback message"],
    [{ detail: [], message: "Fallback message" }, "Fallback message"],
    [{ message: "Missing detail" }, "Missing detail"],
  ])("formats response %j as a readable message", async (body, message) => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        jsonResponse(body, { status: 422, statusText: "Unprocessable Entity" }),
      ),
    );

    await expect(
      customMutator("/test", { method: "POST" }),
    ).rejects.toMatchObject({
      message,
      status: 422,
    });
  });
});

describe("customMutator — response dates", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockIsClientSide.mockReturnValue(true);
    mockGetSystemHeaders.mockReturnValue({});
  });

  it("returns server timestamps as Dates and user inputs verbatim", async () => {
    const execution = {
      id: "exec-1",
      started_at: "2024-03-10T09:30:00Z",
      inputs: { when: "2024-03-10T09:30:00", at: "2024-03-10T09:30:00Z" },
      nodes: [{ input_default: { when: "2024-03-10T09:30:00Z" } }],
    };
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => jsonResponse(execution)),
    );

    const res = await customMutator<{
      data: typeof execution;
      status: number;
      headers: Headers;
    }>("/test", {
      method: "GET",
    });

    expect(res.data.started_at).toBeInstanceOf(Date);
    expect(res.data.inputs).toEqual(execution.inputs);
    expect(res.data.nodes[0].input_default).toEqual(
      execution.nodes[0].input_default,
    );
    expect(JSON.parse(JSON.stringify(res.data.inputs))).toEqual(
      execution.inputs,
    );
  });
});

describe("customMutator — team scoping headers", () => {
  function sentHeaders() {
    return vi.mocked(fetch).mock.calls[0][1]?.headers as Record<string, string>;
  }

  beforeEach(() => {
    vi.clearAllMocks();
    mockIsClientSide.mockReturnValue(true);
    mockGetSystemHeaders.mockReturnValue({});
    mockGetTraceData.mockReturnValue({});
    // Simulate a nav context where a team is active (e.g. viewing a team).
    useOrgTeamStore.setState({
      activeOrgID: "org-1",
      activeTeamID: "nav-team",
      orgs: [],
      teams: [],
      isLoaded: true,
    });
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => jsonResponse({})),
    );
  });

  it("stamps the active-team context header when no per-request team is given", async () => {
    await customMutator("/test", { method: "POST" });
    expect(sentHeaders()[ORG_HEADER_NAME]).toBe("org-1");
    expect(sentHeaders()[TEAM_HEADER_NAME]).toBe("nav-team");
  });

  it("pins an explicit per-request team over the active-team context", async () => {
    await customMutator("/test", {
      method: "POST",
      headers: { [TEAM_HEADER_NAME]: "chosen-team" },
    });
    expect(sentHeaders()[TEAM_HEADER_NAME]).toBe("chosen-team");
  });

  it("pins an explicit persisted org and team over navigation context", async () => {
    await customMutator("/test", {
      method: "POST",
      headers: {
        [ORG_HEADER_NAME]: "persisted-org",
        [TEAM_HEADER_NAME]: "persisted-team",
      },
    });
    expect(sentHeaders()[ORG_HEADER_NAME]).toBe("persisted-org");
    expect(sentHeaders()[TEAM_HEADER_NAME]).toBe("persisted-team");
  });

  it("drops active org and team for personal-scope sentinels", async () => {
    await customMutator("/test", {
      method: "POST",
      headers: { [ORG_HEADER_NAME]: "", [TEAM_HEADER_NAME]: "" },
    });
    expect(ORG_HEADER_NAME in sentHeaders()).toBe(false);
    expect(TEAM_HEADER_NAME in sentHeaders()).toBe(false);
  });

  it("drops the active-team header for the org-home sentinel (empty X-Team-Id)", async () => {
    await customMutator("/test", {
      method: "POST",
      headers: { [TEAM_HEADER_NAME]: "" },
    });
    // Org context is preserved, but the team header is suppressed → org-home.
    expect(sentHeaders()[ORG_HEADER_NAME]).toBe("org-1");
    expect(TEAM_HEADER_NAME in sentHeaders()).toBe(false);
  });

  it("never forwards the empty org-home sentinel to the backend on the server path", async () => {
    mockIsClientSide.mockReturnValue(false);
    await customMutator("/test", {
      method: "POST",
      headers: { [TEAM_HEADER_NAME]: "" },
    });
    expect(TEAM_HEADER_NAME in sentHeaders()).toBe(false);
  });
});

describe("customMutator — banned account", () => {
  let replace: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    vi.clearAllMocks();
    mockIsClientSide.mockReturnValue(true);
    mockGetSystemHeaders.mockReturnValue({});
    mockGetTraceData.mockReturnValue({});
    replace = vi
      .spyOn(window.location, "replace")
      .mockImplementation(() => undefined);
  });

  afterEach(() => {
    replace.mockRestore();
  });

  function respondWith(status: number, body: unknown) {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => jsonResponse(body, { status })),
    );
  }

  it("signs the user out on the banned 403", async () => {
    respondWith(403, {
      detail: {
        code: "account_banned",
        message: "This account has been banned.",
      },
    });

    await expect(customMutator("/api/foo", { method: "GET" })).rejects.toThrow(
      "This account has been banned.",
    );
    expect(replace).toHaveBeenCalledWith("/logout?reason=banned");
  });

  it("shows a closed account when it will be erased, with Keep my account", async () => {
    respondWith(401, { detail: "This account is closed." });

    await expect(customMutator("/api/foo", { method: "GET" })).rejects.toThrow(
      "This account is closed.",
    );
    expect(replace).toHaveBeenCalledWith("/account-closed");
  });

  it("checks a session that has ended with the auth backend", async () => {
    respondWith(401, {
      detail: {
        code: "session_revoked",
        message: "Your session has ended. Please sign in again.",
      },
    });

    await expect(customMutator("/api/foo", { method: "GET" })).rejects.toThrow(
      "Your session has ended. Please sign in again.",
    );
    await vi.waitFor(() =>
      expect(validateSession).toHaveBeenCalledWith({ force: true }),
    );
    expect(replace).not.toHaveBeenCalled();
  });

  it.each([
    ["another 403", 403, { detail: "Admin access required" }],
    [
      "the banned code on another status",
      401,
      { detail: { code: "account_banned" } },
    ],
    ["another 401", 401, { detail: "Not authenticated" }],
    [
      "the closed detail on another status",
      403,
      { detail: "This account is closed." },
    ],
  ])("leaves the user signed in on %s", async (_, status, body) => {
    respondWith(status, body);

    await expect(
      customMutator("/api/foo", { method: "GET" }),
    ).rejects.toBeDefined();
    expect(replace).not.toHaveBeenCalled();
  });
});

describe("customMutator — an organization the caller can no longer act in", () => {
  const NOT_A_MEMBER = "User is not an active member of this organization";
  const PERSONAL = {
    id: "org-personal",
    name: "Personal",
    slug: "personal",
    avatarUrl: null,
    isPersonal: true,
    memberCount: 1,
  };
  const TEAM_A = {
    ...PERSONAL,
    id: "org-a",
    name: "A",
    slug: "a",
    isPersonal: false,
    memberCount: 3,
  };
  const TEAM_B = { ...TEAM_A, id: "org-b", name: "B", slug: "b" };
  let answer: (response: Response) => void = () => {};
  const fetchMock = vi.fn(
    () =>
      new Promise<Response>((resolve) => {
        answer = resolve;
      }),
  );

  beforeEach(() => {
    vi.clearAllMocks();
    mockIsClientSide.mockReturnValue(true);
    mockGetSystemHeaders.mockReturnValue({});
    mockGetTraceData.mockReturnValue({});
    useOrgTeamStore.setState({
      activeOrgID: TEAM_A.id,
      activeTeamID: null,
      orgs: [PERSONAL, TEAM_A, TEAM_B],
      teams: [],
      isLoaded: true,
      personalOrgID: PERSONAL.id,
      awaitingPersonalOrg: false,
    });
    vi.stubGlobal("fetch", fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    useOrgTeamStore.setState({
      activeOrgID: null,
      activeTeamID: null,
      orgs: [],
      teams: [],
      personalOrgID: null,
      awaitingPersonalOrg: false,
    });
    window.localStorage.clear();
  });

  async function refuse(request: Promise<unknown>) {
    await vi.waitFor(() => expect(fetchMock).toHaveBeenCalled());
    answer(jsonResponse({ detail: NOT_A_MEMBER }, { status: 403 }));
    await expect(request).rejects.toThrow(NOT_A_MEMBER);
  }

  it("opens the caller's own personal organization when the open one is refused", async () => {
    await refuse(customMutator("/api/foo", { method: "GET" }));

    expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL.id);
  });

  it("reports the refusal against the organization the request named, so one opened while it was out stays open", async () => {
    const request = customMutator("/api/foo", { method: "GET" });
    useOrgTeamStore.getState().setActiveOrg(TEAM_B.id);

    await refuse(request);

    expect(
      (fetchMock.mock.calls[0] as unknown as [string, RequestInit])[1]
        .headers as Record<string, string>,
    ).toMatchObject({ [ORG_HEADER_NAME]: TEAM_A.id });
    expect(useOrgTeamStore.getState().activeOrgID).toBe(TEAM_B.id);
  });
});

describe("customMutator — server-side auth", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockIsClientSide.mockReturnValue(false);
    vi.mocked(environment.isServerSide).mockReturnValue(true);
    vi.stubGlobal("fetch", vi.fn());
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    mockIsClientSide.mockReset();
    vi.mocked(environment.isServerSide).mockReset();
    vi.mocked(getServerAuthToken).mockReset();
  });

  it("fails rather than calling the backend without a signed-in user's token", async () => {
    vi.mocked(getServerAuthToken).mockRejectedValue(
      new AuthTokenUnavailableError(),
    );

    await expect(
      customMutator("/api/library/agents", { method: "GET" }),
    ).rejects.toMatchObject({ status: 503 });
    expect(fetch).not.toHaveBeenCalled();
  });
});
