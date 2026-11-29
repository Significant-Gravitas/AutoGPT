import { REDACTED, redactCredentialPaths } from "@/lib/credential-paths";

// A parameter whose value is a credential, a one-time link token or code, an
// OAuth state or nonce, or what a person typed into a sign-in form. Names are
// matched whatever their case: newPassword, access_token, client_assertion,
// X-Amz-Signature, and Telegram's login `hash`.
const SECRET_NAME =
  /pass(?:word|wd)|secret|token|signature|assertion|^(?:code|code_verifier|state|nonce|email|otp|pwd|key|api[-_]?key|auth|sig|hash|jwt|ticket)$/i;
// An address's domain, read from just after its "@". Bounded, so checking a
// value costs one pass over it however it was crafted.
const EMAIL_DOMAIN = /[\w-]{1,63}(?:\.[\w-]{1,63}){0,8}\.[a-z]{2,24}/iy;
const EMAIL_LOCAL_CHARACTER = /[\w.+-]/;

// A parameter after "?", "&", "#" or ";" (which also ends an HTML-escaped
// "&amp;"). Its value runs to the next of those, whitespace or a quote.
const PARAM = /([?&#;])([^=&#?;\s"'<>]+)=([^?&#;\s"'<>]*)/g;
// A masked value, and the rest of it past a ";" or "?", which some servers
// read as part of it.
const MASKED_VALUE_REST = /=\[REDACTED\][^&#\s"'<>]+/g;
// A page whose own path is the token, inside quotes, as autocapture records a
// link's href; redactCredentialPaths finds one only where a URL starts.
const QUOTED_PAGE_TOKEN =
  /(["'])((?:[a-z][a-z\d+.-]*:)?\/\/[^/?#\s"']*)?(\/(?:link\/(?!slack(?:[/?#\s"']|$))|share\/(?:chat\/)?))(?![[\]"'])[^/?#\s"']+/gi;
// Text with none of these holds nothing to mask.
const MAY_HOLD_SECRET = /=|\/(?:link|share|api)\//i;
// How deep a value is read: one level for each URL it sits in, and one for
// each time it was encoded. Anything deeper is masked whole.
const MAX_DEPTH = 6;
const ESCAPES = /(?:%[\da-f]{2})+/gi;
const ASCII_ESCAPE = /%([0-7][\da-f])/gi;

/**
 * Mask the secrets a URL carries, wherever in `text` it appears, keeping
 * everything else: the value of each parameter named like a secret, or
 * holding an email address, becomes "[REDACTED]" (its name stays, so a reader
 * still sees which one was there), and so does each path segment that is a
 * credential itself. A value that is itself a URL, as a redirect's `next`
 * carries one, is masked the same way and keeps its encoding. For analytics,
 * which reads the other parameters; Sentry masks every value
 * (sentry-url-redaction.ts).
 */
export function redactURLSecrets(text: string): string {
  return redact(text, 0);
}

function redact(text: string, depth: number): string {
  if (!MAY_HOLD_SECRET.test(text)) return text;
  const masked = text
    .replace(
      PARAM,
      (_, start: string, name: string, value: string) =>
        `${start}${name}=${redactValue(name, value, depth)}`,
    )
    .replace(MASKED_VALUE_REST, `=${REDACTED}`)
    .replace(QUOTED_PAGE_TOKEN, `$1$2$3${REDACTED}`);
  return redactCredentialPaths(masked);
}

// A secret's value goes whole. Any other is read as a URL of its own, and if
// nothing in it was masked, it goes whole when it holds an address.
function redactValue(name: string, value: string, depth: number) {
  if (!value || value === REDACTED) return value;
  if (SECRET_NAME.test(decode(name))) return REDACTED;
  const nested = redactNested(value, depth + 1);
  if (nested !== value) return nested;
  return holdsEmailAddress(decodeFully(value)) ? REDACTED : value;
}

// A value is decoded until it shows a parameter or a path, masked there, and
// encoded again, only when something in it was masked.
function redactNested(value: string, depth: number): string {
  if (MAY_HOLD_SECRET.test(value)) {
    return depth > MAX_DEPTH ? REDACTED : redact(value, depth);
  }
  const decoded = decode(value);
  if (decoded === value) return value;
  if (depth > MAX_DEPTH) return REDACTED;
  const inner = redactNested(decoded, depth + 1);
  if (inner === decoded) return value;
  return inner === REDACTED ? REDACTED : encodeURIComponent(inner);
}

function decodeFully(value: string) {
  let decoded = value;
  for (let depth = 0; depth <= MAX_DEPTH; depth++) {
    const next = decode(decoded);
    if (next === decoded) break;
    decoded = next;
  }
  return decoded;
}

function holdsEmailAddress(text: string) {
  for (let at = text.indexOf("@"); at > -1; at = text.indexOf("@", at + 1)) {
    if (at === 0 || !EMAIL_LOCAL_CHARACTER.test(text[at - 1])) continue;
    EMAIL_DOMAIN.lastIndex = at + 1;
    if (EMAIL_DOMAIN.test(text)) return true;
  }
  return false;
}

// One layer of encoding. A stray "%" or a broken UTF-8 sequence leaves the
// escapes around it to be decoded, so it can't keep a "?" or "=" hidden.
function decode(text: string) {
  return text.replace(/\+/g, " ").replace(ESCAPES, (run) => {
    try {
      return decodeURIComponent(run);
    } catch {
      return run.replace(ASCII_ESCAPE, (_, hex: string) =>
        String.fromCharCode(parseInt(hex, 16)),
      );
    }
  });
}
