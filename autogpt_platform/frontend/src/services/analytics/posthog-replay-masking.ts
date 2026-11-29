import { REDACTED } from "@/lib/credential-paths";
import { holdsEmailAddress, redactURLSecrets } from "@/lib/url-secrets";
import type { CapturedNetworkRequest } from "posthog-js";

// posthog-js filters a recorded request's bodies itself only when no mask
// function is set, so this one filters them as it would, and more: a body
// that may hold a credential, a long number such as a card's, or an email
// address (one a person typed into a form, or their account's) is left out,
// and so is one past 64 KB.
// These checks catch harmless bodies too (any "auth", any id of nine digits),
// which only costs a replay detail. Any other body keeps its text with the
// secrets its URLs carry masked, such as a share's link in a response.
const BODY_CREDENTIAL =
  /password|secret|passwd|api[-_]?key|auth|credentials|mysql_pwd|private[-_]?key|token/i;
const LONG_NUMBER = /\d(?:[ -]?\d){8,}/;
// Attributes with no URL in them, which a replay needs as they were to draw
// the page: a class list, an inline style, a stylesheet's text (rrweb names
// it `_cssText`).
const NOT_URL_ATTRIBUTES = new Set(["class", "style", "_cssText"]);
// A file inlined in the markup (an image's `data:` source).
const INLINE_FILE = /^\s*data:/i;
// Masking a longer body would hold the page's main thread for longer than a
// replay detail is worth.
const LONGEST_BODY = 64 * 1024;

/**
 * Session replay's `maskCapturedNetworkRequestFn`. posthog-js passes it every
 * network entry a recording keeps, with its bodies when the project records
 * them, and the URL it records for the page itself (the page's meta event,
 * `$pageview` and `$url_changed`), so the secrets those carry are masked
 * before they are recorded. URLs in the page's markup go through
 * maskRecordedAttribute.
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
 * any other attribute's URL carries are masked before they are recorded. A
 * class list, a style and an inlined file hold none, and stay as they are.
 */
export function maskRecordedAttribute(name: string, value: string) {
  if (NOT_URL_ATTRIBUTES.has(name) || INLINE_FILE.test(value)) return value;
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
  if (
    body.length > LONGEST_BODY ||
    BODY_CREDENTIAL.test(body) ||
    LONG_NUMBER.test(body) ||
    holdsEmailAddress(body)
  ) {
    return REDACTED;
  }
  return redactURLSecrets(body);
}
