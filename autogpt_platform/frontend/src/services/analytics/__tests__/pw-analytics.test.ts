import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const STORAGE_KEY = "autogpt-pw-analytics";
const CAPTURE = {
  key: "phc_journey",
  host: "http://analytics.journey.invalid",
};

async function load() {
  vi.resetModules();
  const [{ environment }, consent] = await Promise.all([
    import("@/services/environment"),
    import("@/services/consent/consent"),
  ]);
  return { environment, consent };
}

describe("Playwright analytics capture", () => {
  beforeEach(() => {
    window.localStorage.clear();
    vi.stubEnv("NEXT_PUBLIC_POSTHOG_KEY", "");
    vi.stubEnv("NEXT_PUBLIC_COOKIEBOT_CBID", "");
  });

  afterEach(() => {
    vi.unstubAllEnvs();
    window.localStorage.clear();
  });

  it("runs PostHog against the stored host, with analytics allowed and nothing else, in a Playwright build", async () => {
    vi.stubEnv("NEXT_PUBLIC_PW_TEST", "true");
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(CAPTURE));
    const { environment, consent } = await load();

    expect(environment.getPostHogCredentials()).toEqual(CAPTURE);
    expect(environment.isPostHogEnabled()).toBe(true);
    expect(consent.getConsent()).toEqual({
      analytics: true,
      advertising: false,
      preferences: false,
    });
    // Nothing the server renders changes: there is still no consent manager.
    expect(consent.isConsentManagerConfigured()).toBe(false);
  });

  it("is never read outside a Playwright build", async () => {
    vi.stubEnv("NEXT_PUBLIC_PW_TEST", "false");
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(CAPTURE));
    const { environment, consent } = await load();

    expect(environment.getPostHogCredentials().key).toBe("");
    expect(environment.isPostHogEnabled()).toBeFalsy();
    expect(consent.getConsentAnswer()).toBeNull();
  });

  it.each([
    ["nothing stored", null],
    ["no key", JSON.stringify({ key: "", host: CAPTURE.host })],
    ["no host", JSON.stringify({ key: CAPTURE.key })],
    ["not JSON", "phc_journey"],
  ])("does nothing with %s", async (_, stored) => {
    vi.stubEnv("NEXT_PUBLIC_PW_TEST", "true");
    if (stored !== null) window.localStorage.setItem(STORAGE_KEY, stored);
    const { environment, consent } = await load();

    expect(environment.isPostHogEnabled()).toBeFalsy();
    expect(consent.getConsentAnswer()).toBeNull();
  });
});
