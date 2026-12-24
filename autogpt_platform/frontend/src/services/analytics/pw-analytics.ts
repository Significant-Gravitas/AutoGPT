import type { ConsentState } from "@/services/consent/consent";

// Playwright builds only (`NEXT_PUBLIC_PW_TEST=true`): a journey stores
// `{ "key": "<project key>", "host": "<URL it captures>" }` here before the
// app loads. The browser then runs PostHog against that host, as for a
// visitor who allowed analytics, so the journey reads what analytics would be
// sent without a build of its own. With `"consent": "cookiebot"` it instead
// follows the visitor's Cookiebot answer like any other, so a journey can read
// what is sent for each answer. The app never writes it, and any other build
// never reads it.
export const PW_ANALYTICS_STORAGE_KEY = "autogpt-pw-analytics";

interface PwAnalytics {
  key: string;
  host: string;
  consent?: "cookiebot";
}

export const PW_ANALYTICS_CONSENT: ConsentState = Object.freeze({
  analytics: true,
  advertising: false,
  preferences: false,
});

export function getPwAnalytics(): PwAnalytics | null {
  if (process.env.NEXT_PUBLIC_PW_TEST !== "true") return null;
  if (typeof window === "undefined") return null;
  try {
    const value: unknown = JSON.parse(
      window.localStorage.getItem(PW_ANALYTICS_STORAGE_KEY) ?? "null",
    );
    return isPwAnalytics(value) ? value : null;
  } catch {
    return null;
  }
}

/** Whether a journey's analytics take PW_ANALYTICS_CONSENT as the answer. */
export function isPwAnalyticsConsentForced(): boolean {
  const pwAnalytics = getPwAnalytics();
  return pwAnalytics !== null && pwAnalytics.consent !== "cookiebot";
}

function isPwAnalytics(value: unknown): value is PwAnalytics {
  if (typeof value !== "object" || value === null) return false;
  const { key, host, consent } = value as Record<string, unknown>;
  return (
    typeof key === "string" &&
    key !== "" &&
    typeof host === "string" &&
    host !== "" &&
    (consent === undefined || consent === "cookiebot")
  );
}
