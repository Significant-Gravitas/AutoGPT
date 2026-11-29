import { REDACTED } from "@/lib/sentry-url-redaction";
import { server } from "@/mocks/mock-server";
import { http, HttpResponse } from "msw";
import { gunzipSync } from "node:zlib";
import posthog from "posthog-js";
import { afterEach, expect, test, vi } from "vitest";
import { scrubURLSecrets } from "../posthog-url-secrets";

// The real posthog-js, so an upgrade that sends a page's URL somewhere new,
// or keeps the landing page under another name, fails here.

const HOST = "https://posthog.test";
const TOKEN = "r3s3t-t0k3n";

interface Sent {
  path: string;
  body: string;
}

// happy-dom holds the page to the same-origin policy, preflights included.
const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
};

// Event batches are gzipped; a flag request is base64, maybe in a form field.
function decode(url: URL, bytes: Uint8Array) {
  const gzipped = bytes[0] === 0x1f && bytes[1] === 0x8b;
  const text = Buffer.from(gzipped ? gunzipSync(bytes) : bytes).toString(
    "utf8",
  );
  if (url.searchParams.get("compression") !== "base64") return text;
  const encoded = text.startsWith("data=")
    ? decodeURIComponent(text.slice(5))
    : text;
  return Buffer.from(encoded, "base64").toString("utf8");
}

function eventsIn(sent: Sent[]) {
  return sent
    .filter(({ path }) => path === "/e/" || path === "/i/v0/e/")
    .flatMap(({ body }) => {
      const parsed = JSON.parse(body);
      return Array.isArray(parsed) ? parsed : (parsed.batch ?? [parsed]);
    });
}

afterEach(() => {
  posthog.opt_out_capturing();
});

test("posthog-js sends a reset link's token nowhere: not in an event, its person properties, nor a flag request", async () => {
  const sent: Sent[] = [];
  server.use(
    http.options(
      `${HOST}/*`,
      () => new HttpResponse(null, { status: 204, headers: CORS }),
    ),
    http.all(`${HOST}/*`, async ({ request }) => {
      const url = new URL(request.url);
      sent.push({
        path: url.pathname,
        body: decode(url, new Uint8Array(await request.arrayBuffer())),
      });
      return url.pathname.startsWith("/flags")
        ? HttpResponse.json(
            { flags: {}, errorsWhileComputingFlags: false },
            { headers: CORS },
          )
        : HttpResponse.json({ status: 1 }, { headers: CORS });
    }),
  );
  const origin = window.location.origin;
  window.history.replaceState({}, "", `/reset-password?token=${TOKEN}`);
  vi.spyOn(document, "referrer", "get").mockReturnValue(
    `${origin}/login?next=%2Freset-password%3Ftoken%3D${TOKEN}`,
  );

  posthog.init("phc_test", {
    api_host: HOST,
    persistence: "memory",
    request_batching: false,
    capture_pageview: false,
    capture_pageleave: false,
    autocapture: false,
    disable_session_recording: true,
    disable_surveys: true,
    disable_external_dependency_loading: true,
    opt_out_useragent_filter: true,
    before_send: [scrubURLSecrets],
  });
  // As the app's page view tracker sends it.
  posthog.capture("$pageview", { $current_url: window.location.href });

  const sentEvents = () => eventsIn(sent).map((event) => event.event);
  await vi.waitFor(() => expect(sentEvents()).toContain("$pageview"), {
    timeout: 10_000,
  });
  const flagRequests = () =>
    sent.filter(({ path }) => path.startsWith("/flags"));
  const before = flagRequests().length;
  // Signing in, after which posthog-js sends the landing page as the
  // person's initial URL, and asks for their flags again.
  posthog.identify("user-1", { email: "someone@example.com" });
  await vi.waitFor(
    () => {
      expect(sentEvents()).toContain("$identify");
      expect(flagRequests().length).toBeGreaterThan(before);
    },
    { timeout: 10_000 },
  );

  const maskedLink = `${origin}/reset-password?token=${REDACTED}`;
  const events = eventsIn(sent);
  const pageView = events.find((event) => event.event === "$pageview");
  expect(pageView.properties.$current_url).toBe(maskedLink);
  expect(pageView.properties.$referrer).toBe(
    `${origin}/login?next=%2Freset-password%3Ftoken%3D${encodeURIComponent(REDACTED)}`,
  );
  const identify = events.find((event) => event.event === "$identify");
  expect(identify.$set_once.$initial_current_url).toBe(maskedLink);
  expect(identify.$set.email).toBe("someone@example.com");
  const flagRequest = JSON.parse(flagRequests().at(-1)?.body ?? "{}");
  expect(flagRequest.person_properties.$initial_current_url).toBe(maskedLink);
  expect(
    sent.filter(({ body }) => body.includes(TOKEN)).map(({ path }) => path),
  ).toEqual([]);
});
