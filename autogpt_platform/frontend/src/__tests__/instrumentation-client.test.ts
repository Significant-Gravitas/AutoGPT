import { throwNotFoundErrorsLikeBrowsers } from "@/tests/integrations/translation";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { ErrorEvent } from "@sentry/nextjs";

const mirrorEvent = vi.hoisted(() => vi.fn((event: ErrorEvent) => event));
vi.mock("@/services/analytics/sentry-posthog", () => ({
  createPostHogSentryProcessor: () => mirrorEvent,
}));
vi.mock("@/services/analytics/posthog-capture", () => ({
  capturePostHogEvent: vi.fn(),
}));

const { initMock, reportingObserverIntegrationMock } = vi.hoisted(() => ({
  initMock: vi.fn(),
  reportingObserverIntegrationMock: vi.fn((options?: { types?: string[] }) => ({
    name: "ReportingObserver",
    options,
  })),
}));

vi.mock("@sentry/nextjs", () => {
  function stubIntegration(name: string) {
    return vi.fn(() => ({ name }));
  }

  return {
    init: initMock,
    getClient: () => undefined,
    reportingObserverIntegration: reportingObserverIntegrationMock,
    captureConsoleIntegration: stubIntegration("CaptureConsole"),
    extraErrorDataIntegration: stubIntegration("ExtraErrorData"),
    browserProfilingIntegration: stubIntegration("BrowserProfiling"),
    httpClientIntegration: stubIntegration("HttpClient"),
    featureFlagsIntegration: stubIntegration("FeatureFlags"),
    replayIntegration: stubIntegration("Replay"),
    browserSessionIntegration: stubIntegration("BrowserSession"),
    userTimingIntegration: stubIntegration("UserTiming"),
    withStaticSpan: <T>(callback: T) => callback,
    captureRouterTransitionStart: vi.fn(),
  };
});

const nativeRemoveChild = Node.prototype.removeChild;
const nativeInsertBefore = Node.prototype.insertBefore;

afterEach(() => {
  vi.unstubAllEnvs();
  Node.prototype.removeChild = nativeRemoveChild;
  Node.prototype.insertBefore = nativeInsertBefore;
});

describe("Sentry client instrumentation", () => {
  it("passes each navigation Next starts on to Sentry", async () => {
    const Sentry = await import("@sentry/nextjs");
    const { onRouterTransitionStart } = await import(
      "../../instrumentation-client"
    );

    onRouterTransitionStart("/link/t-1", "push");

    expect(Sentry.captureRouterTransitionStart).toHaveBeenCalledWith(
      "/link/t-1",
      "push",
    );
  });

  it("does not forward browser deprecation reports to Sentry", async () => {
    await import("../../instrumentation-client");

    expect(initMock).toHaveBeenCalledTimes(1);
    expect(reportingObserverIntegrationMock).toHaveBeenCalledTimes(1);

    const types = reportingObserverIntegrationMock.mock.calls[0][0]?.types;

    expect(types).toBeDefined();
    expect(types).not.toContain("deprecation");
    expect(types).toEqual(expect.arrayContaining(["crash", "intervention"]));
  });

  it("sends envelopes to the same-origin tunnel without cookies", async () => {
    vi.resetModules();
    initMock.mockClear();
    vi.stubEnv(
      "NEXT_PUBLIC_SENTRY_DSN",
      "https://key@o4505260022104064.ingest.us.sentry.io/4507946746380288",
    );
    await import("../../instrumentation-client");
    vi.unstubAllEnvs();

    const { tunnel, transportOptions } = initMock.mock.calls[0][0];

    expect(tunnel).toBe(
      "/relay/snentry?o=4505260022104064&p=4507946746380288&r=us",
    );
    expect(transportOptions?.fetchOptions?.credentials).toBe("omit");
  });

  it("starts with no tunnel when no DSN is configured", async () => {
    vi.resetModules();
    initMock.mockClear();
    vi.stubEnv("NEXT_PUBLIC_SENTRY_DSN", "");
    await import("../../instrumentation-client");
    vi.unstubAllEnvs();

    const { enabled, tunnel } = initMock.mock.calls[0][0];

    expect(enabled).toBe(false);
    expect(tunnel).toBeUndefined();
  });

  it("drops Next's handled RSC fetch fallback but keeps other fetch errors", async () => {
    await import("../../instrumentation-client");

    const { beforeSend } = initMock.mock.calls[0][0];
    const fetchError = {
      exception: {
        values: [{ type: "TypeError", value: "Failed to fetch" }],
      },
    };
    const rscFallback = {
      ...fetchError,
      logger: "console",
      extra: {
        arguments: [
          "Failed to fetch RSC payload for https://platform.agpt.co/login. Falling back to browser navigation.",
          { name: "TypeError", message: "Failed to fetch" },
        ],
      },
    };

    expect(beforeSend).toBeTypeOf("function");
    mirrorEvent.mockClear();
    expect(beforeSend(rscFallback, {})).toBeNull();
    expect(mirrorEvent).not.toHaveBeenCalled();
    expect(beforeSend(fetchError, {})).toBe(fetchError);
    expect(mirrorEvent).toHaveBeenCalledExactlyOnceWith(fetchError);
  });

  it("sends errors whose trace context carries no IP address or email", async () => {
    await import("../../instrumentation-client");

    const { beforeSend } = initMock.mock.calls[0][0];
    const event = beforeSend(
      {
        exception: { values: [{ type: "Error", value: "boom" }] },
        contexts: {
          trace: {
            trace_id: "a".repeat(32),
            span_id: "b".repeat(16),
            data: {
              "client.address": "203.0.113.7",
              "user.email": "ada@example.com",
              user: "ada@example.com",
              "user.id": "user-1",
              "url.path": "/library",
            },
          },
        },
      },
      {},
    );

    expect(event.contexts.trace.data).toEqual({
      "user.id": "user-1",
      "url.path": "/library",
    });
  });

  it("drops a browser-injected script's iframe probe but keeps our own frame errors", async () => {
    await import("../../instrumentation-client");

    const { beforeSend } = initMock.mock.calls[0][0];
    const blocked = {
      exception: {
        values: [
          {
            type: "SecurityError",
            value:
              'Blocked a frame with origin "https://platform.agpt.co" from accessing a cross-origin frame.',
          },
        ],
      },
    };
    // As HeyTap Browser's injected script logs it on /onboarding (BUILDER-943).
    const injectedProbe = {
      ...blocked,
      logger: "console",
      extra: {
        arguments: ["无法访问 iframe 的内容:", { name: "SecurityError" }],
      },
    };
    const ourWarning = {
      ...blocked,
      logger: "console",
      extra: {
        arguments: [
          "Could not read the checkout frame",
          { name: "SecurityError" },
        ],
      },
    };

    mirrorEvent.mockClear();
    expect(beforeSend(injectedProbe, {})).toBeNull();
    expect(mirrorEvent).not.toHaveBeenCalled();
    expect(beforeSend(blocked, {})).toBe(blocked);
    expect(beforeSend(ourWarning, {})).toBe(ourWarning);
    expect(mirrorEvent).toHaveBeenCalledTimes(2);
  });

  it("drops DataFast's failed beacon log before it reaches Sentry or PostHog", async () => {
    await import("../../instrumentation-client");

    const { beforeSend } = initMock.mock.calls[0][0];
    const failedBeacon = {
      message: "DataFast: Failed to track pageview - HTTP 400",
      logger: "console",
      extra: {
        arguments: ["DataFast:", "Failed to track pageview - HTTP 400"],
      },
    };

    mirrorEvent.mockClear();
    expect(beforeSend(failedBeacon, {})).toBeNull();
    expect(mirrorEvent).not.toHaveBeenCalled();
  });

  it("traces every transaction but profiles one session in ten", async () => {
    vi.resetModules();
    initMock.mockClear();
    await import("../../instrumentation-client");

    const { tracesSampleRate, profileSessionSampleRate, profileLifecycle } =
      initMock.mock.calls[0][0];

    expect(tracesSampleRate).toBe(1);
    expect(profileSessionSampleRate).toBe(0.1);
    expect(profileLifecycle).toBe("trace");
  });

  it("records no session replay", async () => {
    vi.resetModules();
    initMock.mockClear();
    await import("../../instrumentation-client");

    const options = initMock.mock.calls[0][0];
    expect(options).not.toHaveProperty("replaysSessionSampleRate");
    expect(options).not.toHaveProperty("replaysOnErrorSampleRate");
    const names = options.integrations.map(
      (integration: { name: string }) => integration.name,
    );
    expect(names).not.toContain("Replay");
  });

  it("tags events with the environment the deployment names for itself", async () => {
    vi.resetModules();
    initMock.mockClear();
    vi.stubEnv("NEXT_PUBLIC_SENTRY_ENVIRONMENT", "pr-123");
    await import("../../instrumentation-client");

    expect(initMock.mock.calls[0][0].environment).toBe("pr-123");
  });

  it("tags events with the computed environment when none is named", async () => {
    vi.resetModules();
    initMock.mockClear();
    vi.stubEnv("NEXT_PUBLIC_SENTRY_ENVIRONMENT", undefined);
    vi.stubEnv("NEXT_PUBLIC_APP_ENV", "local");
    vi.stubEnv("NEXT_PUBLIC_BEHAVE_AS", "LOCAL");
    vi.stubEnv("NEXT_PUBLIC_VERCEL_ENV", "");
    vi.stubEnv("VERCEL_ENV", "");
    await import("../../instrumentation-client");

    expect(initMock.mock.calls[0][0].environment).toBe(
      "app:local-behave:local",
    );
  });

  it("keeps text a page translator replaced from throwing when React next updates it", async () => {
    throwNotFoundErrorsLikeBrowsers();
    vi.resetModules();
    await import("../../instrumentation-client");

    const parent = document.createElement("p");
    parent.append("Due Friday");
    const replacedByTranslator = document.createTextNode(
      "Draft the weekly report",
    );

    expect(() => parent.removeChild(replacedByTranslator)).not.toThrow();
    expect(() =>
      parent.insertBefore(document.createElement("span"), replacedByTranslator),
    ).not.toThrow();
    expect(parent.innerHTML).toBe("Due Friday");
  });
});
