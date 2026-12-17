import { REDACTED } from "@/lib/credential-paths";
import { server } from "@/mocks/mock-server";
import { http, HttpResponse } from "msw";
import { gunzipSync } from "node:zlib";
import { PostHog, type PostHogConfig } from "posthog-js";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import {
  maskStoredLandingBeforeFlags,
  maskStoredLandingOnCapture,
  scrubURLSecrets,
} from "../posthog-url-secrets";

// The real posthog-js, so an upgrade that sends a page's URL somewhere new,
// or keeps the landing page under another name, fails here.

const HOST = "https://posthog.test";
const TOKEN = "r3s3t-t0k3n";
const RESET_PAGE = `/reset-password?token=${TOKEN}`;
const CONFIG: Partial<PostHogConfig> = {
  request_batching: false,
  capture_pageview: false,
  capture_pageleave: false,
  autocapture: false,
  disable_session_recording: true,
  disable_surveys: true,
  disable_external_dependency_loading: true,
  opt_out_useragent_filter: true,
};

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

let page = "";
let clients: PostHog[] = [];
let lifecycleListeners: Parameters<typeof window.addEventListener>[] = [];

beforeEach(() => {
  page = window.location.href;
});

afterEach(async () => {
  // shutdown() leaves heatmaps' document listeners installed; turning it off removes them.
  for (const client of clients.filter((c) => c.config.capture_heatmaps)) {
    client.set_config({ capture_heatmaps: false });
  }
  await Promise.all(clients.map((client) => client.shutdown()));
  clients = [];
  for (const listener of lifecycleListeners) {
    window.removeEventListener(...listener);
  }
  lifecycleListeners = [];
  vi.restoreAllMocks();
  window.history.replaceState({}, "", page);
  window.localStorage.clear();
  window.sessionStorage.clear();
  for (const cookie of document.cookie.split("; ").filter(Boolean)) {
    document.cookie = `${cookie.split("=")[0]}=; path=/; max-age=0`;
  }
});

// A client of its own, set up as posthog-provider.tsx sets up the app's.
function startPostHog(config: Partial<PostHogConfig>) {
  const client = new PostHog();
  clients.push(client);
  const listen = vi.spyOn(window, "addEventListener");
  client.init("phc_test", {
    ...CONFIG,
    api_host: HOST,
    ...config,
    loaded: maskStoredLandingBeforeFlags,
    before_send: [maskStoredLandingOnCapture(client), scrubURLSecrets],
  });
  lifecycleListeners.push(
    ...listen.mock.calls.filter(([type]) =>
      ["beforeunload", "pagehide", "pageshow", "unload"].includes(type),
    ),
  );
  listen.mockRestore();
  return client;
}

function visit(path: string, referrer = "") {
  window.history.replaceState({}, "", path);
  vi.spyOn(document, "referrer", "get").mockReturnValue(referrer);
}

function recordRequestsTo(host: string) {
  const sent: Sent[] = [];
  server.use(
    http.options(
      `${host}/*`,
      () => new HttpResponse(null, { status: 204, headers: CORS }),
    ),
    http.all(`${host}/*`, async ({ request }) => {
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
  return sent;
}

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

function flagRequestsIn(sent: Sent[]) {
  return sent
    .filter(({ path }) => path.startsWith("/flags"))
    .map(({ body }) => JSON.parse(body));
}

function pathsHolding(sent: Sent[], text: string) {
  return sent.filter(({ body }) => body.includes(text)).map(({ path }) => path);
}

test("posthog-js sends a reset link's token nowhere: not in an event, its person properties, nor a flag request", async () => {
  const sent = recordRequestsTo(HOST);
  const origin = window.location.origin;
  visit(
    RESET_PAGE,
    `${origin}/login?next=%2Freset-password%3Ftoken%3D${TOKEN}`,
  );
  const client = startPostHog({ persistence: "memory" });
  // As the app's page view tracker sends it.
  client.capture("$pageview", { $current_url: window.location.href });
  // Kept masked from the start: a flag request posthog-js queues behind one
  // in flight is sent without the reload hook running first.
  expect(client.get_property("$initial_person_info")).toMatchObject({
    u: `${origin}/reset-password?token=${REDACTED}`,
  });

  const sentEvents = () => eventsIn(sent).map((event) => event.event);
  await vi.waitFor(() => expect(sentEvents()).toContain("$pageview"), {
    timeout: 10_000,
  });
  const before = flagRequestsIn(sent).length;
  // Signing in, after which posthog-js sends the landing page as the
  // person's initial URL, and asks for their flags again.
  client.identify("user-1", { email: "someone@example.com" });
  await vi.waitFor(
    () => {
      expect(sentEvents()).toContain("$identify");
      expect(flagRequestsIn(sent).length).toBeGreaterThan(before);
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
  expect(
    flagRequestsIn(sent).at(-1).person_properties.$initial_current_url,
  ).toBe(maskedLink);
  expect(pathsHolding(sent, TOKEN)).toEqual([]);
});

test("posthog-js sends a reset link's token in no heatmap, whose data it keys by the page's URL", async () => {
  const sent = recordRequestsTo(HOST);
  visit(RESET_PAGE);
  startPostHog({ persistence: "memory", capture_heatmaps: true });

  document.body.click();
  window.dispatchEvent(new Event("beforeunload"));

  const heatmapsIn = () =>
    eventsIn(sent).filter((event) => event.event === "$$heatmap");
  await vi.waitFor(() => expect(heatmapsIn()).not.toEqual([]), {
    timeout: 10_000,
  });
  expect(Object.keys(heatmapsIn()[0].properties.$heatmap_data)).toEqual([
    `${window.location.origin}/reset-password?token=${REDACTED}`,
  ]);
  expect(pathsHolding(sent, TOKEN)).toEqual([]);
});

test("posthog-js sends the landing a visitor's earlier visit kept masked, before anything is captured", async () => {
  // An earlier visit, as the app ran before it masked the landing: posthog-js
  // keeps the reset link as it was.
  recordRequestsTo("https://earlier.posthog.test");
  visit(RESET_PAGE);
  const earlier = new PostHog();
  clients.push(earlier);
  earlier.init("phc_test", {
    ...CONFIG,
    api_host: "https://earlier.posthog.test",
    persistence: "localStorage",
  });
  earlier.capture("$pageview", { $current_url: window.location.href });
  expect(earlier.get_property("$initial_person_info")).toMatchObject({
    u: expect.stringContaining(TOKEN),
  });
  await earlier.shutdown();

  const sent = recordRequestsTo(HOST);
  visit("/home");
  startPostHog({ persistence: "localStorage" });

  await vi.waitFor(() => expect(flagRequestsIn(sent)).not.toEqual([]), {
    timeout: 10_000,
  });
  expect(flagRequestsIn(sent)[0].person_properties.$initial_current_url).toBe(
    `${window.location.origin}/reset-password?token=${REDACTED}`,
  );
  expect(pathsHolding(sent, TOKEN)).toEqual([]);
});

const SHARE_TOKEN = "5a7e0c1d-9b2f-4e8a-a6d3-0f1e2d3c4b5a";

// posthog-js sends a page leave with sendBeacon as the page unloads.
function recordBeacons(sent: Sent[]) {
  vi.spyOn(navigator, "sendBeacon").mockImplementation((target, data) => {
    const url = new URL(String(target));
    const body = data instanceof Blob ? data.arrayBuffer() : null;
    void body?.then((bytes) =>
      sent.push({
        path: url.pathname,
        body: decode(url, new Uint8Array(bytes)),
      }),
    );
    return true;
  });
}

test.each([
  ["a shared chat", "/share/chat/"],
  ["a shared run", "/share/"],
  ["a setup link", "/link/"],
])(
  "posthog-js sends %s's token in no page view, page leave or flag request",
  async (_, route) => {
    const sent = recordRequestsTo(HOST);
    recordBeacons(sent);
    const origin = window.location.origin;
    visit(`${route}${SHARE_TOKEN}`, `${origin}${route}${SHARE_TOKEN}`);
    // Not "memory": posthog-js shares that store between its clients, so it
    // would still hold the referrer an earlier test stored.
    const client = startPostHog({
      persistence: "localStorage",
      capture_pageleave: true,
    });

    // As the app's page view tracker sends it.
    client.capture("$pageview", { $current_url: window.location.href });
    const sentEvents = () => eventsIn(sent).map((event) => event.event);
    await vi.waitFor(
      () => {
        expect(sentEvents()).toContain("$pageview");
        expect(flagRequestsIn(sent)).not.toEqual([]);
      },
      { timeout: 10_000 },
    );
    window.dispatchEvent(new Event("unload"));
    await vi.waitFor(() => expect(sentEvents()).toContain("$pageleave"), {
      timeout: 10_000,
    });

    const masked = `${origin}${route}${REDACTED}`;
    for (const event of eventsIn(sent)) {
      expect(event.properties).toMatchObject({
        $current_url: masked,
        $pathname: `${route}${REDACTED}`,
        $referrer: masked,
      });
    }
    expect(pathsHolding(sent, SHARE_TOKEN)).toEqual([]);
  },
);
