// The backend's marker for a masked value (backend/util/url_redaction.py),
// shared by Sentry's masking and analytics'.
export const REDACTED = "[REDACTED]";

// The backend's credential routes, matched anywhere (behind /api/proxy too) and
// zero-width so stacked prefixes all match; /api/invitations/pending is kept.
// Also Better Auth's reset link, /api/auth/reset-password/<token>, which only
// this server answers.
const API_CREDENTIAL_SEGMENT =
  /(?=(\/api\/(?:(?:internal\/)?(?:integrations\/(?:[^/?\s]+\/)?webhooks|platform-linking\/(?:user-)?tokens|public\/shared(?:\/chats)?|invitations(?!\/pending(?:[/?\s"']|$)))|auth\/reset-password)\/)([^/?\s]+))/gi;
// The pages whose own path is the token: a setup link, /link/<token> (not
// /link/slack, which is static), and a share, /share/<token> or
// /share/chat/<token>. A route name like /link/[token] holds no token.
const PAGE_TOKEN_ROUTE =
  /\/(?:link\/(?!slack(?:[/?#\s"']|$))|share\/(?!chat\/\[)(?:chat\/)?)(?![[\]"'])/;
const PAGE_TOKEN = /[^/?#\s"'<>()]+/;
const SCHEME = /(?:[a-z][a-z\d+.-]*:)?\/\//;

/**
 * A page's token in a URL that starts where `start` matches (the text's
 * start, a space, a bracket, a quote), with or without an origin. Its groups
 * are what comes before the token, so `$1$2$3` keeps them.
 */
export function pageTokenAfter(start: RegExp) {
  return new RegExp(
    `(${start.source})(${SCHEME.source}[^/?#\\s"']*)?(${PAGE_TOKEN_ROUTE.source})${PAGE_TOKEN.source}`,
    "gi",
  );
}

// In text, a URL starts at the text's start or after a space, "(", "<" or
// "=": `(url)`, `<url>`, `href=/link/<token>`.
const PAGE_CREDENTIAL_SEGMENT = pageTokenAfter(/^|[\s(<=]/);

/**
 * Mask the path segments that are credentials themselves: a setup link's or a
 * share's token, a webhook's id, a reset link's token. Built from the spans,
 * as the backend does, so overlapping matches merge.
 */
export function redactCredentialPaths(text: string) {
  let redacted = "";
  let done = 0;
  for (const match of text.matchAll(API_CREDENTIAL_SEGMENT)) {
    const start = match.index + match[1].length;
    const end = start + match[2].length;
    if (end <= done) continue;
    redacted += text.slice(done, Math.max(start, done)) + REDACTED;
    done = end;
  }
  return (redacted + text.slice(done)).replace(
    PAGE_CREDENTIAL_SEGMENT,
    `$1$2$3${REDACTED}`,
  );
}
