import { fetchRetryingDroppedConnection } from "@/lib/dropped-connection-retry";
import { routeTemplate } from "@/lib/route-template";
import { REDACTED } from "@/lib/credential-paths";
import { redactURL } from "@/lib/sentry-url-redaction";
import * as Sentry from "@sentry/nextjs";

interface RequestFailure {
  status: number;
  method: string;
  url: string;
  errorMessage: string;
}

// A failing endpoint is usually polled or retried, so the same failure lands in
// the console many times a minute on top of the browser's own network line.
const DEDUPE_WINDOW_MS = 10_000;

/**
 * Log one client-side request failure, collapsing repeats of the same
 * (method, url, status) into a single line plus a count.
 */
export function logClientRequestFailure(failure: RequestFailure) {
  const key = `${failure.method} ${failure.url} ${failure.status}`;
  const open = openWindows.get(key);

  if (open) {
    open.suppressed += 1;
    return;
  }

  emit(failure);
  openWindows.set(key, {
    suppressed: 0,
    timer: setTimeout(() => {
      const closed = openWindows.get(key);
      openWindows.delete(key);
      if (closed?.suppressed) {
        console.info(
          `${summarize(failure)} ×${closed.suppressed + 1} in the last ${DEDUPE_WINDOW_MS / 1000}s`,
        );
      }
    }, DEDUPE_WINDOW_MS),
  });
}

/**
 * Log one server-side request failure as one readable line. Not collapsed:
 * server module state is shared across every user's request, so a window
 * would hide one user's failure behind another's.
 */
export function logServerRequestFailure(failure: RequestFailure) {
  const detail = getLoggedDetail(failure).replace(/\s+/g, " ");
  const line = `${summarize(failure, "server")}: ${detail}`;
  if (EXPECTED_STATUSES.has(failure.status)) {
    console.info(line);
  } else {
    console.error(line);
  }
}

/**
 * Fetch a request whose failure the caller reports with this module. Sentry's
 * HttpClient integration files every 5xx on its own as "HTTP Client Error with
 * status code: 500", grouped by call stack, so each failure arrived twice
 * (BUILDER-95D beside BUILDER-95C). The integration captures before fetch
 * resolves, so while the request is in flight `isLoggedRequestFailure` can
 * pick that copy out for `beforeSend` to drop.
 *
 * On the server, a read whose pooled connection to the backend was dead is
 * sent once more. A browser's fetch error carries no cause to go by.
 */
export async function fetchWithFailureLog(url: string, init: RequestInit) {
  const key = requestKey(init.method ?? "GET", url);
  inFlight.set(key, (inFlight.get(key) ?? 0) + 1);
  try {
    return await fetchRetryingDroppedConnection(url, init);
  } finally {
    const remaining = (inFlight.get(key) ?? 1) - 1;
    if (remaining > 0) inFlight.set(key, remaining);
    else inFlight.delete(key);
  }
}

export function isLoggedRequestFailure(event: Sentry.ErrorEvent) {
  const mechanism = event.exception?.values?.[0]?.mechanism?.type ?? "";
  const { method, url } = event.request ?? {};
  if (!mechanism.startsWith("auto.http.client.") || !method || !url) {
    return false;
  }
  return inFlight.has(requestKey(method, url));
}

// The integration sees the absolute URL, while callers pass a relative one.
function requestKey(method: string, url: string) {
  const base = globalThis.location?.href ?? "http://localhost";
  return `${method.toUpperCase()} ${new URL(url, base).href}`;
}

const inFlight = new Map<string, number>();

// The open windows outlive a test file; reset them between cases.
export function resetClientRequestFailureLog() {
  openWindows.forEach(({ timer }) => clearTimeout(timer));
  openWindows.clear();
}

interface OpenWindow {
  suppressed: number;
  timer: ReturnType<typeof setTimeout>;
}

const openWindows = new Map<string, OpenWindow>();

// Outcomes the app asks for and handles: a signed-out read of a gated resource,
// a permission the user lacks (re-auth, email verification, waitlist), the
// paywall, an absent or deleted resource, and a request the user abandoned
// (the proxy answers 499 when the browser hangs up). They leave a breadcrumb
// for whatever error follows, but are not issues of their own.
const EXPECTED_STATUSES = new Set([401, 402, 403, 404, 499]);

interface ExpectedAnswer {
  method: string;
  route: string;
  status: number;
  detail: string;
}

// The parts route's refusal of a part whose take was thrown away. The upload
// queue matches the same detail, so only this answer is read as a discard.
export const DISCARDED_RECORDING_DETAIL = "This recording was discarded";

// One feature's answers that it asks for and handles, each named by route,
// status and the server's detail. The same status elsewhere, or another
// detail on the route, is still reported.
const EXPECTED_ANSWERS: ExpectedAnswer[] = [
  // A recording part still on its way when the person threw its take away
  // (Retry recording, Discard recording): the server has dropped the take and
  // refuses the part (BUILDER-9A6). A part of a take that is still being
  // recorded refused this way is reported by the upload queue itself.
  {
    method: "POST",
    route: "/api/onboarding/brain-dump/parts",
    status: 409,
    detail: DISCARDED_RECORDING_DETAIL,
  },
];

function isExpected(failure: RequestFailure, route: string) {
  if (EXPECTED_STATUSES.has(failure.status)) return true;
  return EXPECTED_ANSWERS.some(
    (answer) =>
      answer.method === failure.method &&
      answer.route === route &&
      answer.status === failure.status &&
      answer.detail === failure.errorMessage,
  );
}

// Long enough for a validation detail, short enough that an HTML error page
// from a proxy does not ride along.
const MAX_DETAIL_LENGTH = 300;

// The server's sentence can name a person for the one who asked ("already on
// the setup waiting for ana@example.com"), and a log is read by others.
const ADDRESS =
  /[^\s"<>()[\]{},;:=]+@[^\s"'<>()[\]{},;:]*[^\s"'<>()[\]{},;:.!?]/g;
// Replaced before the cut, which could leave half of an address behind.
const MAX_DETAIL_READ = 2000;

function getLoggedDetail({ errorMessage }: RequestFailure) {
  return errorMessage
    .slice(0, MAX_DETAIL_READ)
    .replace(ADDRESS, REDACTED)
    .slice(0, MAX_DETAIL_LENGTH);
}

function emit(failure: RequestFailure) {
  // A shared chat's or a setup link's path is its credential.
  const url = redactURL(failure.url);
  const route = routeTemplate(url);
  const message = summarize(failure);

  if (isExpected(failure, route)) {
    console.info(message);
    Sentry.addBreadcrumb({
      category: "http.client.failure",
      level: "info",
      message,
      data: { status: failure.status, method: failure.method, route },
    });
    return;
  }

  const detail = getLoggedDetail(failure);
  console.info(message, detail);
  Sentry.captureMessage(message, {
    level: failure.status >= 500 ? "error" : "warning",
    fingerprint: [
      "client-request-failure",
      `${failure.method} ${route}`,
      statusClass(failure.status),
    ],
    tags: {
      "http.method": failure.method,
      "http.route": route,
      "http.status_code": String(failure.status),
    },
    contexts: {
      request_failure: {
        method: failure.method,
        route,
        path: url.split("?")[0],
        status: failure.status,
        detail,
      },
    },
  });
}

function summarize(
  { method, url, status }: RequestFailure,
  side: "client" | "server" = "client",
) {
  return `Request failed on ${side}: ${method} ${routeTemplate(redactURL(url))} ${status}`;
}

function statusClass(status: number) {
  return status >= 100 && status < 600
    ? `${Math.floor(status / 100)}xx`
    : "0xx";
}
