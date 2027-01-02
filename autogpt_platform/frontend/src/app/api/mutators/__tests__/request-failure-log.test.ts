import * as Sentry from "@sentry/nextjs";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import {
  afterAll,
  afterEach,
  beforeAll,
  beforeEach,
  describe,
  expect,
  it,
  vi,
} from "vitest";

import { routeTemplate } from "@/lib/route-template";
import {
  logClientRequestFailure,
  resetClientRequestFailureLog,
} from "../request-failure-log";

// A real Sentry client with the browser's console capture, so the events and
// their grouping are built exactly as they are in production.
const sent: Sentry.ErrorEvent[] = [];
const breadcrumbs: Sentry.Breadcrumb[] = [];
// Spied before init, so Sentry's console patch wraps the spy.
const consoleInfo = vi
  .spyOn(console, "info")
  .mockImplementation(() => undefined);

beforeAll(() => {
  vi.spyOn(console, "warn").mockImplementation(() => undefined);
  vi.spyOn(console, "error").mockImplementation(() => undefined);
  Sentry.init({
    dsn: "https://examplePublicKey@o0.ingest.sentry.io/0",
    transport: () => ({
      send: () => Promise.resolve({}),
      flush: () => Promise.resolve(true),
    }),
    integrations: [
      Sentry.captureConsoleIntegration({ levels: ["fatal", "error", "warn"] }),
    ],
    beforeSend(event) {
      sent.push(event);
      return null;
    },
    beforeBreadcrumb(breadcrumb) {
      if (breadcrumb.category === "http.client.failure") {
        breadcrumbs.push(breadcrumb);
      }
      return breadcrumb;
    },
  });
});

beforeEach(() => {
  sent.length = 0;
  breadcrumbs.length = 0;
  consoleInfo.mockClear();
});

afterEach(() => {
  resetClientRequestFailureLog();
  vi.useRealTimers();
});

afterAll(() => {
  vi.restoreAllMocks();
});

const SESSION_A = "9c1f6a52-3c0e-4b7e-9d0a-6f1e2b3c4d5e";
const SESSION_B = "0d4b2e61-8a7f-4c3d-b2e1-7a6f5e4d3c2b";

function fail(status: number, url: string, method = "GET") {
  logClientRequestFailure({
    status,
    method,
    url,
    errorMessage: "Backend sent no response within 30000ms",
  });
}

// The details the backend refuses a recording part with, read from its own
// source, so rewording either side fails here and not as noise in Sentry.
function partRefusalDetails() {
  const routes = readFileSync(
    resolve(
      dirname(fileURLToPath(import.meta.url)),
      "../../../../../../backend/backend/api/features/onboarding_dump/routes.py",
    ),
    "utf8",
  );
  const start = routes.indexOf("async def upload_brain_dump_part");
  const end = routes.indexOf('@router.post("/finalize"');
  expect(start, "upload_brain_dump_part in routes.py").toBeGreaterThanOrEqual(
    0,
  );
  expect(end, "the /finalize route after it").toBeGreaterThan(start);
  const handler = routes.slice(start, end);
  return Array.from(
    handler.matchAll(/status_code=409,\s*detail="([^"]+)"/g),
    (match) => match[1],
  );
}

// Sentry's flush waits on real timers, so close the dedupe window on fake ones
// and hand back the real clock before flushing.
async function closeWindowAndFlush() {
  vi.advanceTimersByTime(10_000);
  vi.useRealTimers();
  await Sentry.flush(2000);
}

describe("client request failures in Sentry", () => {
  it("titles a server failure with its method, route and status", async () => {
    fail(504, `/api/chat/sessions/${SESSION_A}/stream?resume=1`);
    await Sentry.flush(2000);

    expect(sent).toHaveLength(1);
    expect(sent[0].message).toBe(
      "Request failed on client: GET /api/chat/sessions/{id}/stream 504",
    );
    expect(sent[0].level).toBe("error");
    expect(JSON.stringify(sent[0])).not.toContain("[object Object]");
    expect(sent[0].contexts?.request_failure).toMatchObject({
      route: "/api/chat/sessions/{id}/stream",
      path: `/api/chat/sessions/${SESSION_A}/stream`,
      status: 504,
    });
  });

  it("groups one route's server failures together, and apart from other routes", async () => {
    fail(504, `/api/chat/sessions/${SESSION_A}`);
    fail(502, `/api/chat/sessions/${SESSION_B}`);
    fail(504, "/api/credits/trial/cancel", "POST");
    await Sentry.flush(2000);

    // Sentry may hand the events over in any order.
    const sessions = [
      "client-request-failure",
      "GET /api/chat/sessions/{id}",
      "5xx",
    ];
    const trialCancel = [
      "client-request-failure",
      "POST /api/credits/trial/cancel",
      "5xx",
    ];
    expect(sent).toHaveLength(3);
    expect(
      Object.fromEntries(
        sent.map((event) => [
          event.contexts?.request_failure?.path,
          event.fingerprint,
        ]),
      ),
    ).toEqual({
      [`/api/chat/sessions/${SESSION_A}`]: sessions,
      [`/api/chat/sessions/${SESSION_B}`]: sessions,
      "/api/credits/trial/cancel": trialCancel,
    });
  });

  it("reports a request the app got wrong as a warning in its own 4xx issue", async () => {
    fail(400, `/api/graphs/${SESSION_A}/execute/7`, "POST");
    fail(422, `/api/graphs/${SESSION_B}/execute/9`, "POST");
    await Sentry.flush(2000);

    expect(sent.map((event) => event.level)).toEqual(["warning", "warning"]);
    expect(sent[0].fingerprint).toEqual([
      "client-request-failure",
      "POST /api/graphs/{id}/execute/{id}",
      "4xx",
    ]);
    expect(sent[1].fingerprint).toEqual(sent[0].fingerprint);
  });

  it.each([
    [401, "signed out"],
    [402, "paywall"],
    [403, "permission the user lacks"],
    [404, "deleted resource"],
    [499, "user abandoned the request"],
  ])("leaves only a breadcrumb for an expected %i (%s)", async (status) => {
    fail(status, "/api/experts/identities");
    await Sentry.flush(2000);

    expect(sent).toHaveLength(0);
    expect(breadcrumbs).toEqual([
      expect.objectContaining({
        level: "info",
        message: `Request failed on client: GET /api/experts/identities ${status}`,
      }),
    ]);
  });

  it("sends one event for a burst of the same failure and counts the rest in the console", async () => {
    vi.useFakeTimers();
    for (let i = 0; i < 12; i++) fail(504, "/api/chat/connections");
    await closeWindowAndFlush();

    expect(sent).toHaveLength(1);
    expect(consoleInfo).toHaveBeenLastCalledWith(
      "Request failed on client: GET /api/chat/connections 504 ×12 in the last 10s",
    );
  });

  it("reports the same failure again once the window has passed", async () => {
    vi.useFakeTimers();
    fail(504, "/api/chat/connections");
    await closeWindowAndFlush();
    fail(504, "/api/chat/connections");
    await Sentry.flush(2000);

    expect(sent).toHaveLength(2);
  });

  describe("a recording part refused because its take was discarded", () => {
    const route = "/api/onboarding/brain-dump/parts";

    it("is the one 409 the parts route answers", () => {
      expect(new Set(partRefusalDetails()).size).toBe(1);
    });

    // BUILDER-9A6: the last part of a take the person threw away, still on
    // its way when the server dropped the take.
    it("leaves only a breadcrumb", async () => {
      const [detail] = partRefusalDetails();
      logClientRequestFailure({
        status: 409,
        method: "POST",
        url: route,
        errorMessage: detail,
      });
      await Sentry.flush(2000);

      expect(sent).toHaveLength(0);
      expect(breadcrumbs).toEqual([
        expect.objectContaining({
          level: "info",
          message: `Request failed on client: POST ${route} 409`,
        }),
      ]);
    });

    it.each([
      ["another detail on the route", "POST", route, 409, "Unsupported"],
      ["another status on the route", "POST", route, 413, null],
      ["the answer from another route", "POST", "/api/onboarding", 409, null],
      ["the answer to another method", "DELETE", route, 409, null],
    ])("still reports %s", async (_case, method, url, status, detail) => {
      logClientRequestFailure({
        status,
        method,
        url,
        errorMessage: detail ?? partRefusalDetails()[0],
      });
      await Sentry.flush(2000);

      expect(sent).toHaveLength(1);
    });
  });

  it("does not ship a proxy's HTML error page", async () => {
    logClientRequestFailure({
      status: 502,
      method: "POST",
      url: "/api/credits/trial/cancel",
      errorMessage: `<!DOCTYPE html>${"<div>cloudflare</div>".repeat(200)}`,
    });
    await Sentry.flush(2000);

    const detail = sent[0].contexts?.request_failure?.detail;
    expect(typeof detail === "string" && detail.length).toBe(300);
  });
});

describe("routeTemplate", () => {
  it.each([
    ["/api/library/agents", "/api/library/agents"],
    [`/api/library/agents/${SESSION_A}`, "/api/library/agents/{id}"],
    ["/api/executions/12345?page=2", "/api/executions/{id}"],
    ["/api/files/3f9a8b7c6d5e4f30", "/api/files/{id}"],
    ["/api/store/agents/V1StGXR8_Z5jdHi6B-myT", "/api/store/agents/{id}"], // pragma: allowlist secret
    [
      "/api/store/agents/alice/email-digest",
      "/api/store/agents/alice/email-digest",
    ],
    ["/api/users/someone%40example.com", "/api/users/{id}"],
    ["/api/integrations/codex/login", "/api/integrations/codex/login"],
  ])("%s → %s", (url, expected) => {
    expect(routeTemplate(url)).toBe(expected);
  });
});

it("leaves only somebody's address out of a refusal", async () => {
  logClientRequestFailure({
    status: 409,
    method: "POST",
    url: "/api/admin/org-customer-setups",
    errorMessage:
      "This payment reference is already on the setup waiting for ana!@example.com.",
  });
  await Sentry.flush();

  expect(sent).toHaveLength(1);
  // Not the whole event: its stack quotes this test's own lines.
  const { message, contexts, tags, breadcrumbs: trail } = sent[0];
  expect(contexts?.request_failure?.detail).toBe(
    "This payment reference is already on the setup waiting for [REDACTED].",
  );
  expect(JSON.stringify({ message, contexts, tags, trail })).not.toContain(
    "ana!@example.com",
  );
  expect(JSON.stringify(consoleInfo.mock.calls)).not.toContain(
    "ana!@example.com",
  );
});

it.each([
  [
    `{"detail":[{"loc":["body","email"],"input":"ana@example.com","type":"value_error"}]}`,
    `{"detail":[{"loc":["body","email"],"input":"[REDACTED]","type":"value_error"}]}`,
  ],
  [
    "Two of them (ana@example.com, o'brien+x@example.co.uk): choose one!",
    "Two of them ([REDACTED], [REDACTED]): choose one!",
  ],
  ["Seats: 3 @ $20 each", "Seats: 3 @ $20 each"],
  // Cut in the middle of the address, were it cut first.
  [`${"x ".repeat(147)}ana@example.com is taken`, `${"x ".repeat(147)}[REDAC`],
])("keeps the rest of %s", (errorMessage, detail) => {
  logClientRequestFailure({
    status: 409,
    method: "POST",
    url: "/api/admin/org-customer-setups",
    errorMessage,
  });

  expect(consoleInfo).toHaveBeenLastCalledWith(expect.any(String), detail);
});
