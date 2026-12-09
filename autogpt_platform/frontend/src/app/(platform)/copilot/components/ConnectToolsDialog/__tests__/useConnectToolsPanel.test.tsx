import { server } from "@/mocks/mock-server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, renderHook, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const { capturePostHogEvent, openOAuthPopup } = vi.hoisted(() => ({
  capturePostHogEvent: vi.fn(),
  openOAuthPopup: vi.fn(),
}));

vi.mock("@/services/analytics/posthog-capture", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/services/analytics/posthog-capture")
  >()),
  capturePostHogEvent,
}));

vi.mock("@/lib/oauth-popup", () => ({
  OAUTH_ERROR_POPUP_BLOCKED: "Popup blocked",
  preOpenOAuthPopup: () => null,
  openOAuthPopup,
}));

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  toast: vi.fn(),
  useToast: () => ({ toast: vi.fn() }),
  useToastOnFail: () => () => {},
}));

// Recommendations only exist behind the brain-dump flag; these tests are
// about what the panel does once it is on.
vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => {
  const actual =
    await importOriginal<
      typeof import("@/services/feature-flags/use-get-flag")
    >();
  return {
    ...actual,
    useGetFlag: () => false,
  };
});

import { useConnectToolsPanel } from "../useConnectToolsPanel";

const PROVIDERS_URL =
  "http://localhost:3000/api/proxy/api/internal/integrations/providers";
const CREDENTIALS_URL =
  "http://localhost:3000/api/proxy/api/internal/integrations/credentials";
const RECOMMENDED_URL =
  "http://localhost:3000/api/proxy/api/internal/onboarding/brain-dump/recommended-providers";
const DETECTED_TOOLS_URL =
  "http://localhost:3000/api/proxy/api/internal/onboarding/brain-dump/detected-tools";
const OAUTH_LOGIN_URL =
  "http://localhost:3000/api/proxy/api/internal/integrations/:provider/login";
const OAUTH_CALLBACK_URL =
  "http://localhost:3000/api/proxy/api/internal/integrations/:provider/callback";

const POLL_MS = 2_500;
// Long enough for the requests in flight to answer, short of the next poll.
const SETTLE_MS = 100;
// How long the panel waits for a mailbox connected in it to be scanned.
const MAILBOX_SCAN_WAIT_MS = 30_000;

const REGISTRY = [
  {
    name: "microsoft",
    display_name: "Microsoft",
    description: "Outlook, Teams and OneDrive",
    supported_auth_types: ["oauth2"],
  },
  {
    name: "github",
    display_name: "GitHub",
    description: "Code host",
    supported_auth_types: ["oauth2", "api_key"],
  },
  {
    name: "linear",
    display_name: "Linear",
    description: "Issue tracker",
    supported_auth_types: ["api_key"],
  },
];

const LINEAR_TOOL = {
  slug: "linear",
  display_name: "Linear",
  provider_id: "linear",
  confidence: "high",
  category: "pm",
};

const GMAIL_SCANNED = { ready: true, mail_provider: "google", tools: [] };
const BOTH_SCANNED = {
  ready: true,
  mail_provider: "both",
  tools: [LINEAR_TOOL],
};

function stub(recommendations: { provider: string; reason?: string }[]) {
  server.use(
    http.get(PROVIDERS_URL, () =>
      HttpResponse.json([
        {
          name: "notion",
          description: "Docs and wikis",
          supported_auth_types: ["api_key"],
        },
        {
          name: "slack",
          description: "Team chat",
          supported_auth_types: ["oauth2"],
        },
      ]),
    ),
    http.get(CREDENTIALS_URL, () => HttpResponse.json([])),
    http.get(RECOMMENDED_URL, () =>
      HttpResponse.json({ ready: true, providers: recommendations }),
    ),
  );
}

// Answers from `answer` at the time of each request; counts the requests.
function serveDetectedTools(answer: () => object) {
  const requests = { count: 0 };
  server.use(
    http.get(DETECTED_TOOLS_URL, () => {
      requests.count += 1;
      return HttpResponse.json(answer());
    }),
  );
  return requests;
}

function serveOAuth() {
  server.use(
    http.get(OAUTH_LOGIN_URL, ({ params }) =>
      HttpResponse.json({
        login_url: `https://${String(params.provider)}.test/oauth`,
        state_token: `state-${String(params.provider)}`,
      }),
    ),
    http.post(OAUTH_CALLBACK_URL, ({ params }) =>
      HttpResponse.json({
        id: `cred-${String(params.provider)}`,
        provider: String(params.provider),
        type: "oauth2",
        title: String(params.provider),
        scopes: [],
        username: null,
      }),
    ),
  );
}

function popupAnswering(promise: Promise<{ code: string; state: string }>) {
  return {
    promise,
    cleanup: { abort: vi.fn() },
    popupBlocked: false,
    fallbackBlocked: false,
  };
}

function deferred<T = void>() {
  let resolve: (value: T) => void = () => {};
  const promise = new Promise<T>((settle) => {
    resolve = settle;
  });
  return { promise, resolve };
}

function capturedEvents(name: string) {
  return capturePostHogEvent.mock.calls
    .filter(([event]) => event === name)
    .map(([, properties]) => properties as Record<string, unknown>);
}

function wrapper({ children }: { children: ReactNode }) {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return (
    <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  );
}

function setup() {
  return renderHook(() => useConnectToolsPanel(), { wrapper });
}

async function advance(ms: number) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
}

beforeEach(() => {
  capturePostHogEvent.mockReset();
  openOAuthPopup.mockReset();
});

describe("useConnectToolsPanel — recommendation mapping", () => {
  it("swaps the registry blurb for the model's reason", async () => {
    stub([{ provider: "notion", reason: "You said your notes live there" }]);

    const { result } = setup();

    await waitFor(() =>
      expect(result.current.recommendedProviders).toHaveLength(1),
    );
    expect(result.current.recommendedProviders[0]).toMatchObject({
      id: "notion",
      name: "Notion",
      description: "You said your notes live there",
    });
  });

  it("keeps the registry blurb when the model returns no reason", async () => {
    stub([{ provider: "notion", reason: "" }]);

    const { result } = setup();

    await waitFor(() =>
      expect(result.current.recommendedProviders).toHaveLength(1),
    );
    expect(result.current.recommendedProviders[0].description).toBe(
      "Docs and wikis",
    );
  });

  it("drops picks whose provider is not in the live registry", async () => {
    stub([
      { provider: "retired_tool", reason: "Gone since the job ran" },
      { provider: "slack", reason: "Your team lives in chat" },
    ]);

    const { result } = setup();

    await waitFor(() =>
      expect(result.current.recommendedProviders).toHaveLength(1),
    );
    expect(result.current.recommendedProviders[0].id).toBe("slack");
  });
});

describe("useConnectToolsPanel — selection", () => {
  it("clears a half-typed API key when a different provider is picked", async () => {
    stub([{ provider: "notion" }, { provider: "slack" }]);

    const { result } = setup();
    await waitFor(() => expect(result.current.providers).toHaveLength(2));

    act(() => result.current.handleSelect("notion"));
    act(() =>
      result.current.apiKeyForm.setValue("apiKey", "sk-half-typed", {
        shouldValidate: true,
      }),
    );
    expect(result.current.apiKeyForm.getValues("apiKey")).toBe("sk-half-typed");

    act(() => result.current.handleSelect("slack"));

    expect(result.current.selectedProvider?.id).toBe("slack");
    expect(result.current.selectedMethod).toBeNull();
    // A key typed for the previous provider must not carry over.
    expect(result.current.apiKeyForm.getValues("apiKey")).toBe("");
  });

  it("returns to the list and forgets the chosen method on back", async () => {
    stub([{ provider: "slack" }]);

    const { result } = setup();
    await waitFor(() => expect(result.current.providers).toHaveLength(2));

    act(() => result.current.handleSelect("slack"));
    act(() => result.current.setSelectedMethod("oauth2"));
    expect(result.current.isContinueDisabled).toBe(false);

    act(() => result.current.handleBackToList());

    expect(result.current.selectedProvider).toBeNull();
    expect(result.current.selectedMethod).toBeNull();
    expect(result.current.isContinueDisabled).toBe(true);
    expect(result.current.direction).toBe(-1);
  });

  it("hides Continue for methods it cannot drive", async () => {
    stub([]);

    const { result } = setup();
    await waitFor(() => expect(result.current.providers).toHaveLength(2));

    act(() => result.current.handleSelect("notion"));
    act(() => result.current.setSelectedMethod("host_scoped"));

    expect(result.current.showContinue).toBe(false);

    act(() => result.current.setSelectedMethod("api_key"));

    expect(result.current.showContinue).toBe(true);
    // An empty key form is not submittable.
    expect(result.current.isContinueDisabled).toBe(true);
  });
});

describe("useConnectToolsPanel — inbox discovery polling", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.clearAllTimers();
    vi.useRealTimers();
  });

  it("polls detected tools while not ready and refetches recommendations once ready", async () => {
    let recommendedCalls = 0;
    const detected = serveDetectedTools(() =>
      detected.count === 1
        ? { ready: false, mail_provider: null, tools: [] }
        : {
            ready: true,
            mail_provider: "google",
            tools: [
              {
                slug: "slack",
                display_name: "Slack",
                provider_id: "slack",
                confidence: "high",
                category: "chat",
              },
            ],
          },
    );
    server.use(
      http.get(PROVIDERS_URL, () =>
        HttpResponse.json([
          {
            name: "notion",
            description: "Docs and wikis",
            supported_auth_types: ["api_key"],
          },
          {
            name: "slack",
            description: "Team chat",
            supported_auth_types: ["oauth2"],
          },
        ]),
      ),
      http.get(CREDENTIALS_URL, () => HttpResponse.json([])),
      http.get(RECOMMENDED_URL, () => {
        recommendedCalls += 1;
        if (detected.count < 2) {
          return HttpResponse.json({ ready: true, providers: [] });
        }
        return HttpResponse.json({
          ready: true,
          providers: [
            {
              provider: "slack",
              reason: "Found in your connected inbox",
              source: "inbox",
            },
          ],
        });
      }),
    );

    const { result } = setup();
    await advance(SETTLE_MS);

    expect(detected.count).toBe(1);
    expect(recommendedCalls).toBe(1);
    expect(result.current.inboxProviders).toEqual([]);

    await advance(POLL_MS);
    await advance(SETTLE_MS);

    expect(detected.count).toBe(2);
    expect(recommendedCalls).toBe(2);
    expect(result.current.inboxProviders.map((p) => p.id)).toEqual(["slack"]);
    expect(result.current.inboxSourceLabel).toBe("Gmail");

    // Discovery has answered, so nothing is asked again.
    await advance(POLL_MS * 4);
    expect(detected.count).toBe(2);
  });

  it("asks for the recommendations again when discovery finishes between the panel's first two reads", async () => {
    let recommendedCalls = 0;
    const recommendationsRead = deferred();
    server.use(
      http.get(PROVIDERS_URL, () => HttpResponse.json(REGISTRY)),
      http.get(CREDENTIALS_URL, () => HttpResponse.json([])),
      http.get(RECOMMENDED_URL, () => {
        recommendedCalls += 1;
        const discoveryLanded = recommendedCalls > 1;
        recommendationsRead.resolve();
        return HttpResponse.json({
          ready: true,
          providers: discoveryLanded
            ? [
                {
                  provider: "linear",
                  reason: "Found in your connected inbox",
                  source: "inbox",
                },
              ]
            : [],
        });
      }),
      // Discovery lands after the recommendations were read and before the
      // detected tools are, so their first answer already has the tool.
      http.get(DETECTED_TOOLS_URL, async () => {
        await recommendationsRead.promise;
        return HttpResponse.json({
          ready: true,
          mail_provider: "google",
          tools: [LINEAR_TOOL],
        });
      }),
    );

    const { result } = setup();
    await advance(SETTLE_MS);
    await advance(SETTLE_MS);

    expect(recommendedCalls).toBe(2);
    expect(result.current.inboxProviders.map((p) => p.id)).toEqual(["linear"]);
  });

  it("does not ask for the recommendations again when discovery's first answer has no tools", async () => {
    let recommendedCalls = 0;
    serveDetectedTools(() => GMAIL_SCANNED);
    server.use(
      http.get(PROVIDERS_URL, () => HttpResponse.json(REGISTRY)),
      http.get(CREDENTIALS_URL, () => HttpResponse.json([])),
      http.get(RECOMMENDED_URL, () => {
        recommendedCalls += 1;
        return HttpResponse.json({ ready: true, providers: [] });
      }),
    );

    setup();
    await advance(SETTLE_MS);
    await advance(POLL_MS * 2);

    expect(recommendedCalls).toBe(1);
  });
});

describe("useConnectToolsPanel — a mailbox connected in the panel", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.clearAllTimers();
    vi.useRealTimers();
  });

  function serveMailboxPanel() {
    const scan = { landed: false };
    serveOAuth();
    openOAuthPopup.mockImplementation(() =>
      popupAnswering(Promise.resolve({ code: "auth-code", state: "state" })),
    );
    server.use(
      http.get(PROVIDERS_URL, () => HttpResponse.json(REGISTRY)),
      http.get(CREDENTIALS_URL, () => HttpResponse.json([])),
      http.get(RECOMMENDED_URL, () =>
        HttpResponse.json({
          ready: true,
          providers: scan.landed
            ? [
                {
                  provider: "linear",
                  reason: "Found in your connected inbox",
                  source: "inbox",
                },
              ]
            : [],
        }),
      ),
    );
    const detected = serveDetectedTools(() =>
      scan.landed ? BOTH_SCANNED : GMAIL_SCANNED,
    );
    return { scan, detected };
  }

  async function connectWithOAuth(
    result: { current: ReturnType<typeof useConnectToolsPanel> },
    providerId: string,
  ) {
    act(() => result.current.handleSelect(providerId, "search"));
    act(() => result.current.setSelectedMethod("oauth2"));
    act(() => result.current.handleContinue());
    await advance(SETTLE_MS);
  }

  it("checks the inbox again until the new mailbox's scan lands, then shows what it found", async () => {
    const { scan, detected } = serveMailboxPanel();
    const { result } = setup();
    await advance(SETTLE_MS);
    expect(detected.count).toBe(1);

    await connectWithOAuth(result, "microsoft");

    expect(result.current.connectedInSessionCount).toBe(1);
    expect(capturedEvents("connect_tools_connected")).toEqual([
      expect.objectContaining({
        provider_id: "microsoft",
        origin: "search",
        auth_method: "oauth2",
      }),
    ]);

    // The scan is still running: the first check still reads Gmail alone.
    await advance(POLL_MS);
    await advance(SETTLE_MS);
    expect(detected.count).toBe(2);
    expect(result.current.inboxProviders).toEqual([]);

    scan.landed = true;
    await advance(POLL_MS);
    await advance(SETTLE_MS);

    expect(detected.count).toBe(3);
    expect(result.current.inboxProviders.map((p) => p.id)).toEqual(["linear"]);

    // The result names the new mailbox, so the checks stop.
    await advance(POLL_MS * 4);
    expect(detected.count).toBe(3);
  });

  it("stops checking for a mailbox scan that never lands", async () => {
    const { detected } = serveMailboxPanel();
    const { result } = setup();
    await advance(SETTLE_MS);

    await connectWithOAuth(result, "microsoft");
    await advance(MAILBOX_SCAN_WAIT_MS + POLL_MS);
    const checks = detected.count;

    expect(checks).toBeGreaterThan(1);
    expect(checks).toBeLessThanOrEqual(2 + MAILBOX_SCAN_WAIT_MS / POLL_MS);
    await advance(POLL_MS * 4);
    expect(detected.count).toBe(checks);
  });

  it("asks nothing more after connecting a tool that is not a mailbox", async () => {
    const { detected } = serveMailboxPanel();
    const { result } = setup();
    await advance(SETTLE_MS);

    await connectWithOAuth(result, "github");
    expect(result.current.connectedInSessionCount).toBe(1);

    await advance(POLL_MS * 4);
    expect(detected.count).toBe(1);
  });
});

describe("useConnectToolsPanel — connection attribution", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.clearAllTimers();
    vi.useRealTimers();
  });

  it("credits an OAuth connection to the inbox chip it started from when search is used meanwhile", async () => {
    serveOAuth();
    serveDetectedTools(() => GMAIL_SCANNED);
    server.use(
      http.get(PROVIDERS_URL, () => HttpResponse.json(REGISTRY)),
      http.get(CREDENTIALS_URL, () => HttpResponse.json([])),
      http.get(RECOMMENDED_URL, () =>
        HttpResponse.json({
          ready: true,
          providers: [
            {
              provider: "github",
              reason: "Found in your connected inbox",
              source: "inbox",
            },
          ],
        }),
      ),
    );
    const popup = deferred<{ code: string; state: string }>();
    openOAuthPopup.mockReturnValue(popupAnswering(popup.promise));

    const { result } = setup();
    await advance(SETTLE_MS);

    act(() => result.current.handleSelect("github", "inbox_chip"));
    act(() => result.current.setSelectedMethod("oauth2"));
    act(() => result.current.handleContinue());
    await advance(SETTLE_MS);
    expect(openOAuthPopup).toHaveBeenCalledOnce();

    // While GitHub's sign-in window is open, Linear is picked from search.
    act(() => result.current.handleBackToList());
    act(() => result.current.handleSelect("linear", "search"));

    popup.resolve({ code: "auth-code", state: "state-github" });
    await advance(SETTLE_MS);

    const [connected] = capturedEvents("connect_tools_connected");
    expect(connected).toEqual(
      expect.objectContaining({
        origin: "inbox_chip",
        auth_method: "oauth2",
        connected_count_in_session: 1,
      }),
    );
    // A tool an inbox chip offered was read from the mailbox: never named.
    expect(connected).not.toHaveProperty("provider_id");
    expect(connected).not.toHaveProperty("service_id");

    act(() => result.current.trackCompletion("continue"));
    expect(capturedEvents("connect_tools_completed")).toEqual([
      expect.objectContaining({
        connected_count_in_session: 1,
        connected_from_inbox_count: 1,
        connected_from_search_count: 0,
        connected_providers: [],
      }),
    ]);
  });
});

describe("useConnectToolsPanel — the shown event", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.clearAllTimers();
    vi.useRealTimers();
  });

  function servePicks() {
    server.use(
      http.get(PROVIDERS_URL, () => HttpResponse.json(REGISTRY)),
      http.get(RECOMMENDED_URL, () =>
        HttpResponse.json({
          ready: true,
          providers: [
            {
              provider: "github",
              reason: "Pull requests you mentioned",
              source: "conversation",
            },
          ],
        }),
      ),
    );
  }

  it("waits for the connected tools and the inbox before reporting the panel shown", async () => {
    servePicks();
    const credentialsAnswered = deferred();
    const inboxAnswered = deferred();
    server.use(
      http.get(CREDENTIALS_URL, async () => {
        await credentialsAnswered.promise;
        return HttpResponse.json([
          {
            id: "cred-github",
            provider: "github",
            type: "oauth2",
            title: "GitHub",
            scopes: [],
            username: null,
          },
        ]);
      }),
      http.get(DETECTED_TOOLS_URL, async () => {
        await inboxAnswered.promise;
        return HttpResponse.json(GMAIL_SCANNED);
      }),
    );

    const { result } = setup();
    await advance(SETTLE_MS);

    expect(result.current.isLoading).toBe(false);
    expect(result.current.recommendedProviders.map((p) => p.id)).toEqual([
      "github",
    ]);
    expect(capturedEvents("connect_tools_shown")).toEqual([]);

    credentialsAnswered.resolve();
    await advance(SETTLE_MS);
    expect(capturedEvents("connect_tools_shown")).toEqual([]);

    inboxAnswered.resolve();
    await advance(SETTLE_MS);

    expect(capturedEvents("connect_tools_shown")).toEqual([
      expect.objectContaining({
        conversation_pick_count: 1,
        already_connected_count: 1,
        mail_provider: "google",
      }),
    ]);
  });

  it("still reports the panel shown when the connected tools and the inbox fail to load", async () => {
    servePicks();
    server.use(
      http.get(CREDENTIALS_URL, () =>
        HttpResponse.json({ detail: "unavailable" }, { status: 500 }),
      ),
      http.get(DETECTED_TOOLS_URL, () =>
        HttpResponse.json({ detail: "unavailable" }, { status: 500 }),
      ),
    );

    setup();
    await advance(SETTLE_MS);

    expect(capturedEvents("connect_tools_shown")).toEqual([
      expect.objectContaining({
        conversation_pick_count: 1,
        already_connected_count: 0,
        mail_provider: null,
      }),
    ]);
  });
});
