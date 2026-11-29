import { REDACTED } from "@/lib/sentry-url-redaction";
import { redactURLSecrets } from "@/lib/url-secrets";
import posthog, {
  type CapturedNetworkRequest,
  type CaptureResult,
  type Properties,
} from "posthog-js";

// posthog-js keeps the page a visitor first landed on, and the page before
// it, as `u` and `r` under this key, and sends both with every feature flag
// request, which no before_send hook sees. It writes them while capturing an
// event, before before_send runs, so they are masked there.
const STORED_LANDING = "$initial_person_info";
// Deeper than any event posthog-js or the app builds.
const MAX_DEPTH = 32;

/**
 * PostHog `before_send` hook: masks the secrets a URL carries (a reset link's
 * token, a one-time code, an address or password a form put in its URL) in
 * every property of the event, its person properties and initial-URL ones
 * included, wherever they appear: `$current_url`, `$referrer`,
 * `$initial_current_url`, an element's `attr__href`. The rest of each URL is
 * kept (url-secrets.ts). A replay's recording is masked as it is recorded
 * (maskRecordedRequest), so it is passed on as it is.
 */
export function scrubURLSecrets(
  event: CaptureResult | null,
): CaptureResult | null {
  if (!event) return event;
  scrubStoredLanding();
  const { $snapshot_data: snapshot, ...properties } = event.properties;
  const scrubbed: CaptureResult = {
    ...event,
    properties: scrub(properties) as Properties,
  };
  if (snapshot !== undefined) scrubbed.properties.$snapshot_data = snapshot;
  if (event.$set) scrubbed.$set = scrub(event.$set) as Properties;
  if (event.$set_once)
    scrubbed.$set_once = scrub(event.$set_once) as Properties;
  return scrubbed;
}

// posthog-js filters a recorded request's bodies itself only when no mask
// function is set, so this one filters them as it would: a body that may hold
// a credential, or a long number such as a card's, is left out.
const BODY_CREDENTIAL =
  /password|secret|passwd|api[-_]?key|auth|credentials|mysql_pwd|private[-_]?key|token/i;
const LONG_NUMBER = /\d(?:[ -]?\d){8,}/;

/**
 * Session replay's `maskCapturedNetworkRequestFn`: posthog-js passes every
 * URL a recording keeps through it, the page's own included, so the secrets
 * those URLs carry are masked before they are recorded.
 */
export function maskRecordedRequest(
  request: CapturedNetworkRequest,
): CapturedNetworkRequest {
  return {
    ...request,
    name: redactURLSecrets(request.name),
    requestHeaders: maskHeaders(request.requestHeaders),
    responseHeaders: maskHeaders(request.responseHeaders),
    requestBody: maskBody(request.requestBody),
    responseBody: maskBody(request.responseBody),
  };
}

function scrub(value: unknown, depth = 0): unknown {
  if (typeof value === "string") return redactURLSecrets(value);
  if (depth >= MAX_DEPTH || typeof value !== "object" || value === null) {
    return value;
  }
  if (Array.isArray(value)) return value.map((item) => scrub(item, depth + 1));
  if (!isPlainObject(value)) return value;
  return Object.fromEntries(
    Object.entries(value).map(([name, item]) => [name, scrub(item, depth + 1)]),
  );
}

function isPlainObject(value: object) {
  const prototype = Object.getPrototypeOf(value);
  return prototype === Object.prototype || prototype === null;
}

function scrubStoredLanding() {
  try {
    const landing: unknown = posthog.get_property(STORED_LANDING);
    if (typeof landing !== "object" || landing === null) return;
    const { u, r } = landing as { u?: unknown; r?: unknown };
    const url = typeof u === "string" ? redactURLSecrets(u) : u;
    const referrer = typeof r === "string" ? redactURLSecrets(r) : r;
    if (url === u && referrer === r) return;
    posthog.register({
      [STORED_LANDING]: { ...landing, u: url, r: referrer },
    });
  } catch {
    // Analytics must never break the page; the event itself is still masked.
  }
}

function maskHeaders(headers: CapturedNetworkRequest["requestHeaders"]) {
  if (!headers) return headers;
  return Object.fromEntries(
    Object.entries(headers).map(([name, value]) => [
      name,
      redactURLSecrets(value),
    ]),
  );
}

function maskBody(body: string | null | undefined) {
  if (!body) return body;
  return BODY_CREDENTIAL.test(body) || LONG_NUMBER.test(body) ? REDACTED : body;
}
