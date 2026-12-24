import { REDACTED, redactCredentialPaths } from "@/lib/credential-paths";
import type { Breadcrumb, Event } from "@sentry/nextjs";

type SentrySpan = NonNullable<Event["spans"]>[number];

/**
 * Mask the credentials in a URL as the backend does
 * (backend/util/url_redaction.py): every query value is masked and its key
 * kept, and so is every credential path segment. A fragment is treated like a
 * query, since in the browser it can hold an `access_token=` too.
 */
export function redactURL(url: string): string {
  const start = url.search(/[?#]/);
  if (start < 0) return redactCredentialPaths(url);
  return redactCredentialPaths(
    url.slice(0, start) + redactQuery(url.slice(start)),
  );
}

/** Mask the credentials in every URL inside a span description or message. */
export function redactURLsInText(text: string): string {
  return redactCredentialPaths(text.replace(QUERY_IN_TEXT, redactQueryInText));
}

/**
 * An event carries its page as `request.url`, the page before it as Referer,
 * and earlier pages and calls in breadcrumbs and spans. A server error also
 * names the request's path and query in its `nextjs` context, and any context
 * can hold a URL or path in one of its values.
 */
export function redactEventURLs<T extends Event>(event: T): T {
  redactRequestURLs(event.request);
  // An error is named after the page's raw path when its route isn't known.
  if (event.transaction) event.transaction = redactURL(event.transaction);
  event.breadcrumbs?.forEach(redactBreadcrumbURLs);
  const trace = event.contexts?.trace;
  if (trace?.data) redactAttributeURLs(trace.data);
  const nextjs = event.contexts?.nextjs;
  if (typeof nextjs?.request_path === "string") {
    nextjs.request_path = redactURL(nextjs.request_path);
  }
  // Any other context can name a page or a call too: the request logger's
  // `request_failure.path`, an error's own fields.
  for (const context of Object.values(event.contexts ?? {})) {
    if (context) redactURLsInValues(context);
  }
  event.spans?.forEach(redactSpanURLs);
  return event;
}

const MAX_CONTEXT_DEPTH = 8;

function redactURLsInValues(values: Record<string, unknown>, depth = 0) {
  for (const [name, value] of Object.entries(values)) {
    if (typeof value === "string") {
      values[name] = redactURLsInText(value);
    } else if (
      typeof value === "object" &&
      value !== null &&
      depth < MAX_CONTEXT_DEPTH
    ) {
      redactURLsInValues(value as Record<string, unknown>, depth + 1);
    }
  }
}

export function redactSpanURLs<T extends SentrySpan>(span: T): T {
  if (span.description) span.description = redactURLsInText(span.description);
  if (span.data) redactAttributeURLs(span.data);
  return span;
}

// Navigation breadcrumbs record `from` and `to`; fetch and xhr record `url`.
const BREADCRUMB_URL_FIELDS = ["url", "from", "to"];

export function redactBreadcrumbURLs(breadcrumb: Breadcrumb): Breadcrumb {
  const { data } = breadcrumb;
  if (!data) return breadcrumb;
  for (const field of BREADCRUMB_URL_FIELDS) {
    if (typeof data[field] === "string") data[field] = redactURL(data[field]);
  }
  return breadcrumb;
}

// Where fetch, xhr and Next's server spans, the semantic conventions and web
// vitals put a URL.
const URL_ATTRIBUTES = new Set([
  "url",
  "url.full",
  "url.path",
  "url.query",
  "url.fragment",
  "http.url",
  "http.target",
  "http.query",
  "http.fragment",
  "lcp.url",
  "transaction",
]);

function redactAttributeURLs(attributes: Record<string, unknown>) {
  for (const [name, value] of Object.entries(attributes)) {
    const redact = getAttributeRedactor(name);
    if (!redact) continue;
    if (typeof value === "string") {
      attributes[name] = redact(value);
    } else if (Array.isArray(value)) {
      // A header attribute holds one entry per value the header was sent with.
      attributes[name] = value.map((item) =>
        typeof item === "string" ? redact(item) : item,
      );
    }
  }
}

function getAttributeRedactor(name: string) {
  if (name.startsWith(HEADER_ATTRIBUTE_PREFIX)) {
    return (value: string) => redactHeader(name, value);
  }
  // The semantic conventions give a query or fragment without its ? or #.
  if (QUERY_ATTRIBUTES.has(name)) return redactQuery;
  if (URL_ATTRIBUTES.has(name)) return redactURL;
  return null;
}

function redactRequestURLs(request: Event["request"]) {
  if (!request) return;
  if (request.url) request.url = redactURL(request.url);
  // Server events also carry the parsed query, which can't be masked by key.
  if (request.query_string) request.query_string = REDACTED;
  const { headers } = request;
  if (!headers) return;
  for (const [name, value] of Object.entries(headers)) {
    headers[name] = redactHeader(name, value);
  }
}

// Any request header is read as a URL, since the Referer and Next's next-url
// name the page. Next's router state tree names it in a form no rule can parse.
function redactHeader(name: string, value: string) {
  return ROUTER_STATE_HEADER.test(name) ? REDACTED : redactURL(value);
}

const QUERY_ATTRIBUTES = new Set([
  "url.query",
  "url.fragment",
  "http.query",
  "http.fragment",
]);
const HEADER_ATTRIBUTE_PREFIX = "http.request.header.";
const ROUTER_STATE_HEADER = /next[-_]router[-_]state[-_]tree$/i;
const QUERY_IN_TEXT = /[?#](?:[^\s"'<>]|["'](?=[\w&=]))+/g;
const QUERY_VALUE = /=[^&]*/g;

function redactQueryInText(query: string) {
  const trailing = query.match(/\)+$/)?.[0].length ?? 0;
  if (trailing === 0) return redactQuery(query);

  let balance = 0;
  for (const match of query.matchAll(/[()]/g)) {
    balance += match[0] === "(" ? 1 : -1;
  }
  const closingProseParens = Math.min(trailing, Math.max(0, -balance));
  const end = query.length - closingProseParens;
  return redactQuery(query.slice(0, end)) + query.slice(end);
}

function redactQuery(query: string) {
  return query.replace(QUERY_VALUE, `=${REDACTED}`);
}
