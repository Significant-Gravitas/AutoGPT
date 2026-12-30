import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const CBID = "6c00c0de-0000-4000-8000-00000000c0de";
const COOKIE = `autogpt-pw-cookiebot=${CBID}`;

async function load() {
  vi.resetModules();
  return import("./consent");
}

describe("the Playwright build's Cookiebot switch", () => {
  beforeEach(() => {
    vi.stubEnv("NEXT_PUBLIC_COOKIEBOT_CBID", "");
    document.cookie = `${COOKIE}; Path=/`;
  });

  afterEach(() => {
    vi.unstubAllEnvs();
    document.cookie = "autogpt-pw-cookiebot=; Path=/; Max-Age=0";
  });

  it("runs the app with the journey's domain group, in the browser and for a request", async () => {
    vi.stubEnv("NEXT_PUBLIC_PW_TEST", "true");
    const consent = await load();

    expect(consent.isConsentManagerConfigured()).toBe(true);
    expect(consent.getCookiebotCBID(`a=1; ${COOKIE}`)).toBe(CBID);
  });

  it.each(["false", ""])(
    "is never read outside a Playwright build (NEXT_PUBLIC_PW_TEST=%j)",
    async (build) => {
      vi.stubEnv("NEXT_PUBLIC_PW_TEST", build);
      const consent = await load();

      expect(consent.isConsentManagerConfigured()).toBe(false);
      expect(consent.getCookiebotCBID(COOKIE)).toBe("");
    },
  );

  it("takes nothing but a domain group id", async () => {
    vi.stubEnv("NEXT_PUBLIC_PW_TEST", "true");
    const consent = await load();

    expect(
      consent.getCookiebotCBID('autogpt-pw-cookiebot=x" onload="alert(1)'),
    ).toBe("");
  });
});
