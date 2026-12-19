import type { BrowserContext, Request, Route } from "@playwright/test";
import { gunzipSync } from "zlib";
import { PW_ANALYTICS_STORAGE_KEY } from "../../services/analytics/pw-analytics";

// Where the browser sends analytics in a journey that captures them: no such
// host exists (.invalid), and the journey's context answers it itself.
const CAPTURE_HOST = "http://analytics.journey.invalid";
const PROJECT_KEY = "phc_journey_capture";

export interface SentToAnalytics {
  /** The path the browser sent it to: "/e/", "/flags/". */
  path: string;
  /** The body as sent, decompressed and decoded. */
  body: string;
}

export interface CapturedEvent {
  event: string;
  properties: Record<string, unknown>;
  /** When the browser captured it, which can be before it was sent. */
  timestamp?: string;
  $set?: Record<string, unknown>;
  $set_once?: Record<string, unknown>;
}

/**
 * Turns PostHog on in every page `context` opens, as for a visitor who
 * allowed analytics, sending to a host this context answers
 * (services/analytics/pw-analytics.ts; a `NEXT_PUBLIC_PW_TEST=true` build
 * only). With `consent: "cookiebot"` it follows the visitor's Cookiebot
 * answer instead, as for any visitor (cookiebot-stub.ts answers uc.js).
 * Everything the browser sends there is kept, as it was sent.
 */
export async function captureAnalytics(
  context: BrowserContext,
  { consent }: { consent?: "cookiebot" } = {},
) {
  const sent: SentToAnalytics[] = [];
  await context.addInitScript(
    ({ key, value }) => {
      try {
        window.localStorage.setItem(key, value);
      } catch {
        // Opaque origins (about:blank, data:) have no storage.
      }
      // posthog-js sends nothing for a likely bot, and the test's browser
      // says it is one: navigator.webdriver, and HeadlessChrome among its
      // brands.
      Object.defineProperty(Navigator.prototype, "webdriver", {
        get: () => false,
      });
      const { userAgentData } = navigator as Navigator & {
        userAgentData?: {
          brands: { brand: string; version: string }[];
          mobile: boolean;
          platform: string;
          getHighEntropyValues: (hints: string[]) => Promise<unknown>;
          toJSON: () => unknown;
        };
      };
      if (!userAgentData) return;
      const brands = userAgentData.brands.filter(
        ({ brand }) => !/headless/i.test(brand),
      );
      Object.defineProperty(Navigator.prototype, "userAgentData", {
        get: () => ({
          brands,
          mobile: userAgentData.mobile,
          platform: userAgentData.platform,
          getHighEntropyValues: (hints: string[]) =>
            userAgentData.getHighEntropyValues(hints),
          toJSON: () => userAgentData.toJSON(),
        }),
      });
    },
    {
      key: PW_ANALYTICS_STORAGE_KEY,
      value: JSON.stringify({ key: PROJECT_KEY, host: CAPTURE_HOST, consent }),
    },
  );
  await context.route(`${CAPTURE_HOST}/**`, (route) => answer(route, sent));
  return {
    /** Every request body the browser sent to analytics, in order. */
    sent: () => [...sent],
    events: () => sent.flatMap(eventsIn),
  };
}

async function answer(route: Route, sent: SentToAnalytics[]) {
  const request = route.request();
  const url = new URL(request.url());
  if (request.method() === "POST") {
    sent.push({ path: url.pathname, body: decode(request, url) });
  }
  // A request its page abandoned, leaving, can't be answered; it was kept.
  await route.fulfill(reply(url)).catch(() => undefined);
}

// PostHog's remote config script and lazy-loaded extensions: none, so it runs
// on what the app configures. Flags: none set.
function reply(url: URL) {
  if (url.pathname.endsWith(".js")) {
    return { contentType: "text/javascript", body: "" };
  }
  if (url.pathname.startsWith("/flags")) {
    return { json: { flags: {}, errorsWhileComputingFlags: false } };
  }
  return { json: { status: 1 } };
}

// Events go gzipped; a flag request goes base64, maybe in a form field. A
// body that doesn't decode is kept as it came.
function decode(request: Request, url: URL) {
  const bytes = request.postDataBuffer() ?? Buffer.alloc(0);
  try {
    const gzipped = bytes[0] === 0x1f && bytes[1] === 0x8b;
    const text = (gzipped ? gunzipSync(bytes) : bytes).toString("utf8");
    if (url.searchParams.get("compression") !== "base64") return text;
    const encoded = text.startsWith("data=")
      ? decodeURIComponent(text.slice(5))
      : text;
    return Buffer.from(encoded, "base64").toString("utf8");
  } catch {
    return bytes.toString("utf8");
  }
}

// Events as sent: one, an array, or a batch. A body that doesn't parse holds
// none (a poll stops at the first throw); the raw `sent` still has it.
function eventsIn({ path, body }: SentToAnalytics): CapturedEvent[] {
  if (!["/e/", "/i/v0/e/", "/batch/"].includes(path)) return [];
  let parsed: unknown;
  try {
    parsed = JSON.parse(body);
  } catch {
    return [];
  }
  if (Array.isArray(parsed)) return parsed as CapturedEvent[];
  const { batch } = parsed as { batch?: CapturedEvent[] };
  return batch ?? [parsed as CapturedEvent];
}
