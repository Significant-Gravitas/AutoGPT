import { render } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

const posthog = vi.hoisted(() => ({
  init: vi.fn(),
  register: vi.fn(),
  get_property: vi.fn(),
}));
const credentials = vi.hoisted(() => ({
  key: "phc_test" as string,
  host: "https://eu.i.posthog.com",
}));

vi.mock("posthog-js", () => ({ default: posthog }));

vi.mock("@posthog/react", () => ({
  PostHogProvider: ({ children }: { children: React.ReactNode }) => children,
}));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ isUserLoading: true, user: null }),
}));

vi.mock("@/services/environment", () => ({
  environment: {
    isPostHogEnabled: () => true,
    getPostHogCredentials: () => ({
      key: credentials.key,
      host: credentials.host,
    }),
  },
}));

vi.mock("@/services/analytics/posthog-base-properties", () => ({
  getPostHogBaseProperties: () => ({ source: "web", environment: "dev" }),
}));

vi.mock("@/services/analytics/anonymous-id", () => ({
  captureFirstLanding: vi.fn(),
  followAnalyticsConsentForIdentity: () => () => {},
  getAnonymousID: () => null,
}));

vi.mock("../posthog-consent", () => ({
  dropWithoutConsent: vi.fn(),
  followAnalyticsConsent: () => () => {},
  forgetPostHogStorageWithoutConsent: vi.fn(),
  getConsentGatedConfig: () => ({}),
}));

describe("PostHogProvider", () => {
  beforeEach(() => {
    posthog.init.mockClear();
    posthog.register.mockClear();
    posthog.get_property.mockReset();
    credentials.key = "phc_test";
    credentials.host = "https://eu.i.posthog.com";
  });

  it("sends PostHog Cloud traffic through our own domain", async () => {
    const { PostHogProvider } = await import("../posthog-provider");

    render(<PostHogProvider>app</PostHogProvider>);

    expect(posthog.init).toHaveBeenCalledWith(
      "phc_test",
      expect.objectContaining({
        api_host: "/relay/pnosthog",
        ui_host: "https://eu.posthog.com",
        capture_exceptions: false,
      }),
    );
  });

  it("masks the landing PostHog keeps, drops events without consent, masks the secrets their URLs carry, then marks those an admin sends while acting as a user", async () => {
    const { PostHogProvider } = await import("../posthog-provider");
    const { markImpersonatedEvent } = await import(
      "@/services/analytics/posthog-request-context"
    );
    const { scrubURLSecrets } = await import(
      "@/services/analytics/posthog-url-secrets"
    );
    const { reportPlainPageTitle } = await import(
      "@/services/analytics/page-title"
    );
    const { dropWithoutConsent } = await import("../posthog-consent");

    render(<PostHogProvider>app</PostHogProvider>);

    const [maskLanding, ...rest] = posthog.init.mock.calls[0][1].before_send;
    expect(rest).toEqual([
      dropWithoutConsent,
      scrubURLSecrets,
      reportPlainPageTitle,
      markImpersonatedEvent,
    ]);
    const pageView = { event: "$pageview", properties: {} };
    expect(maskLanding(pageView)).toBe(pageView);
    expect(posthog.get_property).toHaveBeenCalledWith("$initial_person_info");
  });

  it("masks the stored landing even when a later step drops the event", async () => {
    const { PostHogProvider } = await import("../posthog-provider");
    posthog.get_property.mockReturnValueOnce({
      u: "https://platform.agpt.co/reset-password?token=r-1",
      r: "$direct",
    });

    render(<PostHogProvider>app</PostHogProvider>);

    // As posthog-js runs them: in order, until one drops the event, as the
    // consent step (mocked here) does without analytics consent.
    let pageView: unknown = { event: "$pageview", properties: {} };
    for (const step of posthog.init.mock.calls[0][1].before_send) {
      pageView = step(pageView);
      if (pageView == null) break;
    }

    expect(pageView).toBeUndefined();
    expect(posthog.register).toHaveBeenCalledWith({
      $initial_person_info: {
        u: "https://platform.agpt.co/reset-password?token=[REDACTED]",
        r: "$direct",
      },
    });
  });

  it("masks the landing PostHog restored before its first flag request", async () => {
    const { PostHogProvider } = await import("../posthog-provider");
    const { maskStoredLandingBeforeFlags } = await import(
      "@/services/analytics/posthog-url-secrets"
    );

    render(<PostHogProvider>app</PostHogProvider>);

    expect(posthog.init.mock.calls[0][1].loaded).toBe(
      maskStoredLandingBeforeFlags,
    );
  });

  it("masks the secrets in the URLs and attributes a session replay records", async () => {
    const { PostHogProvider } = await import("../posthog-provider");
    const { maskRecordedAttribute } = await import(
      "@/services/analytics/posthog-replay-masking"
    );
    const { maskCapturedNetworkRequest } = await import("../posthog-replay");

    render(<PostHogProvider>app</PostHogProvider>);

    const { session_recording } = posthog.init.mock.calls[0][1];
    expect(session_recording.maskAttributeFn).toBe(maskRecordedAttribute);
    expect(session_recording.maskCapturedNetworkRequestFn).toBe(
      maskCapturedNetworkRequest,
    );
  });

  it("records requests in session replays without their query strings", async () => {
    const { PostHogProvider } = await import("../posthog-provider");

    render(<PostHogProvider>app</PostHogProvider>);

    const mask =
      posthog.init.mock.calls[0][1].session_recording
        .maskCapturedNetworkRequestFn;
    expect(
      mask({
        name: "https://agpt.livekit.cloud/rtc/validate?access_token=abc",
        method: "GET",
      }),
    ).toEqual({
      name: "https://agpt.livekit.cloud/rtc/validate",
      method: "GET",
    });
  });

  it("records no request or response bodies in session replays", async () => {
    const { PostHogProvider } = await import("../posthog-provider");

    render(<PostHogProvider>app</PostHogProvider>);

    const { session_recording } = posthog.init.mock.calls[0][1];
    expect(session_recording.recordBody).toBe(false);
    expect(
      session_recording.maskCapturedNetworkRequestFn({
        name: "https://example.com/api/auth/session",
        method: "POST",
        requestBody: '{"password":"hunter2"}',
        responseBody: '{"token":"abc"}',
      }),
    ).toEqual({ name: "https://example.com/api/auth/session", method: "POST" });
  });

  it("talks to a self-hosted PostHog directly", async () => {
    credentials.host = "https://posthog.example.com";
    const { PostHogProvider } = await import("../posthog-provider");

    render(<PostHogProvider>app</PostHogProvider>);

    const config = posthog.init.mock.calls[0][1];
    expect(config.api_host).toBe("https://posthog.example.com");
    expect(config).not.toHaveProperty("ui_host");
  });

  it("registers the base properties once PostHog is initialised", async () => {
    const { PostHogProvider } = await import("../posthog-provider");

    render(<PostHogProvider>app</PostHogProvider>);

    expect(posthog.register).toHaveBeenCalledOnce();
    expect(posthog.register).toHaveBeenCalledWith({
      source: "web",
      environment: "dev",
    });
    expect(posthog.init.mock.invocationCallOrder[0]).toBeLessThan(
      posthog.register.mock.invocationCallOrder[0],
    );
  });

  it("registers nothing without a PostHog key", async () => {
    credentials.key = "";
    const { PostHogProvider } = await import("../posthog-provider");

    render(<PostHogProvider>app</PostHogProvider>);

    expect(posthog.init).not.toHaveBeenCalled();
    expect(posthog.register).not.toHaveBeenCalled();
  });
});
