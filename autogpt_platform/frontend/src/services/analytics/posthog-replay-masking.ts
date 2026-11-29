import { REDACTED } from "@/lib/credential-paths";
import { redactURLSecrets } from "@/lib/url-secrets";
import type { CapturedNetworkRequest } from "posthog-js";

// posthog-js filters a recorded request's bodies itself only when no mask
// function is set, so this one filters them as it would: a body that may hold
// a credential, or a long number such as a card's, is left out. Both checks
// catch harmless bodies too (any "auth", any id of nine digits), which only
// costs a replay detail.
const BODY_CREDENTIAL =
  /password|secret|passwd|api[-_]?key|auth|credentials|mysql_pwd|private[-_]?key|token/i;
const LONG_NUMBER = /\d(?:[ -]?\d){8,}/;

/**
 * Session replay's `maskCapturedNetworkRequestFn`. posthog-js passes it every
 * network entry a recording keeps, and the URL it records for the page itself
 * (the page's meta event, `$pageview` and `$url_changed`), so the secrets
 * those URLs carry are masked before they are recorded. URLs in the page's
 * markup go through maskRecordedAttribute.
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

/**
 * Session replay's `maskAttributeFn`, which rrweb calls with every attribute
 * it records from the page: the secrets a link's `href`, an image's `src` or
 * any other attribute carries are masked before they are recorded.
 */
export function maskRecordedAttribute(_name: string, value: string) {
  return redactURLSecrets(value);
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
