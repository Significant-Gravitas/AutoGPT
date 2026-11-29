import { REDACTED, redactCredentialPaths } from "@/lib/sentry-url-redaction";

// A parameter whose value is a credential, a one-time link token or code, an
// OAuth state, or what a person typed into a sign-in form. Names are matched
// whatever their case: newPassword, access_token, X-Amz-Signature.
const SECRET_NAME =
  /pass(?:word|wd)|secret|token|signature|^(?:code|state|email|otp|pwd|sig|key|api[-_]?key|auth)$/i;
// An address in a value, under any name, raw or percent-encoded once more.
const EMAIL_ADDRESS = /[\w.+-]+(?:@|%40)[\w-]+(?:\.[\w-]+)*\.[a-z]{2,}/i;

// A parameter after "?", "&" or "#", or the ";" of an HTML-escaped "&amp;".
// A value ends at a "?" too: one in a value starts a URL left unencoded in it.
const PARAM = /([?&#;])([^=&#?;\s"'<>]+)=([^?&#;\s"'<>]*)/g;
// The same inside another parameter's value, as a nested URL is encoded:
// "%3F", "%26" or "%23" before it, "%3D" between its name and value.
const ENCODED_PARAM =
  /(%3F|%26|%23)([\w.-]+)%3D((?:[^%&#;\s"'<>]|%(?!26|23|3F)[0-9a-f]{2})*)/gi;
const ENCODED_REDACTED = encodeURIComponent(REDACTED);
// A page whose own path is the token, inside quotes, as autocapture records a
// link's href; redactCredentialPaths finds one only where a URL starts.
const QUOTED_PAGE_TOKEN =
  /(["'])((?:[a-z][a-z\d+.-]*:)?\/\/[^/?#\s"']*)?(\/(?:link\/(?!slack(?:[/?#\s"']|$))|share\/(?:chat\/)?))(?![[\]"'])[^/?#\s"']+/gi;
// Text with none of these holds nothing to mask.
const MAY_HOLD_SECRET = /=|%3D|\/(?:link|share|api)\//i;

/**
 * Mask the secrets a URL carries, wherever in `text` it appears, keeping
 * everything else: the value of each parameter named like a secret, or
 * holding an email address, becomes "[REDACTED]" (its name stays, so a
 * reader still sees which one was there), and so does each path segment that
 * is a credential itself. For analytics, which reads the other parameters;
 * Sentry masks every value (sentry-url-redaction.ts).
 */
export function redactURLSecrets(text: string): string {
  if (!MAY_HOLD_SECRET.test(text)) return text;
  const masked = text
    .replace(ENCODED_PARAM, (param, start, name, value) =>
      isSecret(name, value) ? `${start}${name}%3D${ENCODED_REDACTED}` : param,
    )
    .replace(PARAM, (param, start, name, value) =>
      isSecret(decode(name), value) ? `${start}${name}=${REDACTED}` : param,
    )
    .replace(QUOTED_PAGE_TOKEN, `$1$2$3${REDACTED}`);
  return redactCredentialPaths(masked);
}

function isSecret(name: string, value: string) {
  if (!value || value === REDACTED || value === ENCODED_REDACTED) return false;
  return SECRET_NAME.test(name) || EMAIL_ADDRESS.test(decode(value));
}

function decode(text: string) {
  try {
    return decodeURIComponent(text.replace(/\+/g, " "));
  } catch {
    return text;
  }
}
