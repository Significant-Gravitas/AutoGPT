import type { Event, EventHint, init } from "@sentry/nextjs";

import { isAbortError, isNetworkError } from "@/lib/transient-errors";

// Next.js logs exactly this when a client-side navigation cannot fetch the RSC
// payload (flaky network, tab backgrounded, deploy in progress). It then does a
// full browser navigation to the same URL, so the user sees nothing wrong.
// See next/dist/client/components/router-reducer/fetch-server-response.
const NEXT_RSC_FALLBACK_MESSAGE =
  /^Failed to fetch RSC payload for .+\. Falling back to browser navigation\.$/;

/**
 * True for the Sentry event that captureConsoleIntegration builds from Next's
 * handled RSC fetch fallback. The event's own title is the underlying
 * "TypeError: Failed to fetch", so `ignoreErrors` cannot tell it apart from a
 * real fetch failure in our code; the console text in `extra.arguments` can.
 */
export function isNextRSCNavigationFallback(event: Event) {
  if (event.logger !== "console") return false;
  const args = event.extra?.arguments;
  if (!Array.isArray(args)) return false;
  const [message] = args;
  return typeof message === "string" && NEXT_RSC_FALLBACK_MESSAGE.test(message);
}

// Script some browsers inject into every page (HeyTap Browser), and scrapers
// driving one (QQ Browser, Playwright), walk the page's iframes and log, in
// Chinese, "cannot access the iframe's content" for each cross-origin one the
// browser rightly refuses (BUILDER-943, 942, 8KH). None of it is our code.
const INJECTED_IFRAME_PROBE_MESSAGE = /^无法访问\s*iframe/i;

/**
 * True for that console warning. The event's title is the browser's own
 * "SecurityError: Blocked a frame … from accessing a cross-origin frame",
 * which our code could raise too, so only the injected script's console text
 * in `extra.arguments` marks it.
 */
export function isInjectedIframeProbe(event: Event) {
  if (event.logger !== "console") return false;
  if (event.exception?.values?.[0]?.type !== "SecurityError") return false;
  const args = event.extra?.arguments;
  if (!Array.isArray(args)) return false;
  const [message] = args;
  return (
    typeof message === "string" && INJECTED_IFRAME_PROBE_MESSAGE.test(message)
  );
}

// posthog-js warns that reset() dropped a consented visitor's opt-in, since we
// run with opt_out_capturing_by_default. A sign-out calls reset() and then
// gives the opt-in straight back (resetAnalyticsIdentity), so the warning
// fires on every consented sign-out and nothing is lost (BUILDER-9A7).
const POSTHOG_LOG_PREFIX = "[PostHog.js]";
const POSTHOG_RESET_CONSENT_WARNING = "reset() cleared the stored consent";

/** True for that console warning, matched on posthog-js's own arguments. */
export function isPostHogResetConsentWarning(event: Event) {
  if (event.logger !== "console") return false;
  const args = event.extra?.arguments;
  if (!Array.isArray(args)) return false;
  const [prefix, message] = args;
  return (
    prefix === POSTHOG_LOG_PREFIX &&
    typeof message === "string" &&
    message.startsWith(POSTHOG_RESET_CONSENT_WARNING)
  );
}

// DataFast's script logs this when its own beacon to datafa.st gets no 2xx:
// blocked by an ad blocker or the network (HTTP 0), or refused by DataFast
// (400, 403). The visitor sees nothing, our code has nothing to retry, and
// each status would open an issue of its own.
const DATAFAST_LOG_PREFIX = "DataFast:";
const DATAFAST_TRACKING_FAILURE = /^Failed to track \S+ - HTTP \d+$/;

/** True for that console error, matched on DataFast's own arguments. */
export function isDataFastTrackingFailure(event: Event) {
  if (event.logger !== "console") return false;
  const args = event.extra?.arguments;
  if (!Array.isArray(args)) return false;
  const [prefix, message] = args;
  return (
    prefix === DATAFAST_LOG_PREFIX &&
    typeof message === "string" &&
    DATAFAST_TRACKING_FAILURE.test(message)
  );
}

/**
 * True for a fetch our code caught after the network dropped ("Failed to
 * fetch", "Load failed", "network error"), or a request it cancelled and
 * logged (AbortError). The catch already handles it, and minified frames open
 * a new issue for each browser and build. Still sent: an uncaught one, which
 * shows a missing catch; one an error boundary caught, because the user saw an
 * error page; and an AbortError reported on purpose, such as an aborted
 * IndexedDB transaction. A fetch the browser blocks (CSP, CORS, a bad
 * certificate) fails the same way, so a handled one is not sent either.
 */
export function isHandledTransientFailure(event: Event, hint: EventHint) {
  if (event.tags?.errorBoundary || isBareConsoleError(event)) return false;
  if (event.exception?.values?.[0]?.mechanism?.handled === false) return false;
  const error = hint.originalException;
  if (isNetworkError(error)) return true;
  return isAbortError(error) && event.logger === "console";
}

// Next logs an error a boundary caught as console.error(error), and that
// capture marks the error as sent, so the boundary's own tagged report never
// goes out. Our catches log a message before the error.
function isBareConsoleError(event: Event) {
  if (event.logger !== "console") return false;
  const args = event.extra?.arguments;
  return Array.isArray(args) && typeof args[0] !== "string";
}

// webpack ("Loading chunk 34006 failed.", "Loading CSS chunk 123 failed.")
// and Turbopack ("Failed to load chunk /_next/static/…").
const CHUNK_LOAD_MESSAGE =
  /Loading (CSS )?chunk \S+ failed|Failed to load chunk/;

// Chrome, Safari and Firefox reading `.call` off a module webpack doesn't
// have. Only deploy skew when webpack's own runtime is the frame that threw.
const MISSING_MODULE_MESSAGE =
  /^Cannot read properties of undefined \(reading 'call'\)$|^undefined is not an object \(evaluating '[^']+\.call'\)$|^can't access property "call", \S+ is undefined$/;
const WEBPACK_RUNTIME_PATH = "/_next/static/chunks/webpack-";

type DeploySkewKind = "chunk_load" | "missing_module";

/**
 * How a tab on an older build failed to run the current deployment's code:
 * a chunk it can no longer fetch, or a module its webpack runtime never had.
 * `crashingFrame` is the frame that threw, as text holding its file URL.
 */
export function deploySkewKind(
  name = "",
  message = "",
  crashingFrame = "",
): DeploySkewKind | null {
  if (name === "ChunkLoadError" || CHUNK_LOAD_MESSAGE.test(message)) {
    return "chunk_load";
  }
  if (
    MISSING_MODULE_MESSAGE.test(message) &&
    crashingFrame.includes(WEBPACK_RUNTIME_PATH)
  ) {
    return "missing_module";
  }
  return null;
}

/**
 * Marks a failed on-demand code load as deploy skew: a tab on an older build
 * asked for code the current deployment no longer serves. The event is still
 * sent, so a chunk that fails for another reason stays visible.
 */
export function tagDeploySkew<T extends Event>(event: T): T {
  const exception = event.exception?.values?.[0];
  // Sentry lists frames oldest first, so the one that threw is last.
  const crashingFrame = exception?.stacktrace?.frames?.at(-1)?.filename;
  if (deploySkewKind(exception?.type, exception?.value, crashingFrame)) {
    event.tags = { ...event.tags, deploy_skew: true };
  }
  return event;
}

export const CLIENT_IGNORE_ERRORS = [
  // Session replay (rrweb) serializing DOM snapshots with cross-origin
  // stylesheets (e.g. from browser extensions or CDN-loaded CSS)
  /Not allowed to access cross-origin stylesheet/,
  // Sentry SDK internal issue on some mobile browsers
  /Error invoking postEvent: Method not found/,
  // Cookiebot's own console warning when a crawler re-runs the page's scripts;
  // our layout includes it once (BUILDER-90X).
  /Cookiebot script is included twice/,
];

// Crawler user agents name themselves ("Googlebot/2.1", "GPTBot/1.0") and link
// to their docs ("+http://…"), which no real browser does. Headless and audit
// browsers identify themselves too. An empty user agent is never a person.
const BOT_USER_AGENT =
  /bot\/|bot;|\+https?:\/\/|crawler|spider|slurp|GoogleOther|Google-InspectionTool|HeadlessChrome|Lighthouse|PhantomJS|Prerender|python-requests|curl\/|wget\//i;

export function isFromBot(userAgent: string | undefined) {
  if (!userAgent?.trim()) return true;
  return BOT_USER_AGENT.test(userAgent);
}

// Credentials, and the headers proxies put the visitor's IP address (and
// Vercel the location it resolves from it) in.
const PRIVATE_HEADERS = new Set([
  "cookie",
  "authorization",
  "x-forwarded-for",
  "x-real-ip",
  "x-vercel-forwarded-for",
  "x-vercel-proxied-for",
  "cf-connecting-ip",
  "true-client-ip",
  "x-client-ip",
  "forwarded",
]);
const PRIVATE_HEADER_PREFIX = "x-vercel-ip-";

function isPrivateHeader(name: string) {
  const header = name.toLowerCase();
  return (
    PRIVATE_HEADERS.has(header) || header.startsWith(PRIVATE_HEADER_PREFIX)
  );
}

// Keeps the request's body, cookies, credential headers and the visitor's IP
// address out of server and edge events.
export function stripRequestCredentials<T extends Event>(event: T): T {
  const { request } = event;
  if (!request) return event;
  delete request.data;
  delete request.cookies;
  if (!request.headers) return event;
  request.headers = Object.fromEntries(
    Object.entries(request.headers).filter(([name]) => !isPrivateHeader(name)),
  );
  return event;
}

const SENTRY_USER_FIELDS = new Set(["id", "role"]);

// Error monitoring runs without consent (legitimate interest), so a user is
// known to Sentry by their id and role only: never their email, name or IP
// address, whichever code put them on the scope.
export function stripUserPII<T extends Event>(event: T): T {
  if (!event.user) return event;
  const user = Object.fromEntries(
    Object.entries(event.user).filter(([field]) =>
      SENTRY_USER_FIELDS.has(field),
    ),
  );
  if (Object.keys(user).length) event.user = user;
  else delete event.user;
  return event;
}

// The SDK copies the scope's user id, email and username into every log's and
// span's attributes, web vital spans name the user by email in a bare `user`,
// and server spans carry the visitor's address both as attributes of their own
// (`http.client_ip`, `net.peer.ip`, `client.address`, `network.peer.address`)
// and in every request header (`http.request.header.x_forwarded_for`,
// `…x-real-ip`, `…x_vercel_ip_city`). Names are matched with dots and dashes
// read as underscores, so one fragment covers every spelling.
const IP_ATTRIBUTE_FRAGMENTS = [
  "forwarded",
  "proxied_for",
  "real_ip",
  "connecting_ip",
  "client_ip",
  "vercel_ip",
  "peer_ip",
  "peer_addr",
  "client_address",
  "ip_address",
];

function isIPAttribute(name: string) {
  const key = name.toLowerCase().replace(/[.-]/g, "_");
  if (key === "ip" || key.endsWith("_ip")) return true;
  return IP_ATTRIBUTE_FRAGMENTS.some((fragment) => key.includes(fragment));
}

function isPrivateAttribute(name: string) {
  if (name === "user") return true;
  if (name.startsWith("user.")) return name !== "user.id";
  return isIPAttribute(name);
}

function withoutPrivateAttributes<V>(attributes: Record<string, V>) {
  return Object.fromEntries(
    Object.entries(attributes).filter(([name]) => !isPrivateAttribute(name)),
  );
}

type SentryOptions = NonNullable<Parameters<typeof init>[0]>;
type SentryLog = Parameters<NonNullable<SentryOptions["beforeSendLog"]>>[0];
type SentrySpan = NonNullable<Event["spans"]>[number];

// The names the SDK treats as private in headers and query parameters.
const SDK_PRIVATE_NAMES = {
  deny: ["forwarded", "-ip", "remote-", "via", "-user"],
};

// Sentry collects user details, cookies, headers and bodies unless told not
// to. This keeps it to what it collected while told to send no personal data,
// which the filters here then narrow further.
export const SENTRY_DATA_COLLECTION = {
  userInfo: false,
  cookies: false,
  httpHeaders: { request: SDK_PRIVATE_NAMES, response: SDK_PRIVATE_NAMES },
  httpBodies: [],
  urlQueryParams: SDK_PRIVATE_NAMES,
  genAI: { inputs: false, outputs: false },
  databaseQueryData: false,
  queues: false,
  graphQL: { document: false, variables: false },
  frameContextLines: 7,
} satisfies SentryOptions["dataCollection"];

// Logs are known to Sentry by the user id only, like errors and transactions.
export function stripLogUserPII(log: SentryLog): SentryLog {
  if (!log.attributes) return log;
  log.attributes = withoutPrivateAttributes(log.attributes);
  return log;
}

// Transactions carry their root span's attributes in the trace context and
// every child span's in its own data; an error raised inside a span carries
// that span's attributes in its trace context too. beforeSend and
// beforeSendTransaction are the last places to take the visitor's IP
// address, email and name out of them.
export function stripSpanPII<T extends Event>(event: T): T {
  const trace = event.contexts?.trace;
  if (trace?.data) trace.data = withoutPrivateAttributes(trace.data);
  event.spans?.forEach(stripSpanDataPII);
  return event;
}

// Standalone spans, such as the browser's web vitals, skip
// beforeSendTransaction and pass through beforeSendSpan only.
export function stripSpanDataPII(span: SentrySpan): SentrySpan {
  if (span.data) span.data = withoutPrivateAttributes(span.data);
  return span;
}
