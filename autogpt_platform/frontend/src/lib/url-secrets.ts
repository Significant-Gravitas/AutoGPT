import {
  REDACTED,
  pageTokenAfter,
  redactCredentialPaths,
} from "@/lib/credential-paths";

// A parameter whose value is a credential, a one-time link token or code, an
// OAuth state or nonce, or what a person typed into a sign-in form: a name
// holding one of these anywhere (newPassword, access_token, X-Amz-Signature)…
const SECRET_IN_NAME =
  /pass(?:word|wd)|secret|token|signature|assertion|credential/i;
// …or one of these as a word of it (auth_code, otpCode, access_key,
// session_id, oauth_verifier, Telegram's login `hash`), whatever its case.
const SECRET_WORDS = new Set([
  "apikey",
  "auth",
  "code",
  "hash",
  "jwt",
  "key",
  "nonce",
  "otp",
  "pwd",
  "session",
  "sig",
  "state",
  "ticket",
  "verifier",
]);
// An address is masked wherever it is, so only an exact `email` names one.
// A computer's name is often its owner's: the approval page's address has it
// only until the middleware takes it out (computer-name-middleware.ts), and a
// link to that page can sit in another address, as a sign-in's `next`.
const EXACT_SECRET_NAMES = new Set(["email", "computer_name"]);
// Named like a secret, but public: a PKCE challenge, an error's code.
const PUBLIC_NAMES = new Set([
  "code_challenge",
  "code_challenge_method",
  "error_code",
]);
// An address's domain, read from just after its "@". Bounded, so checking a
// value costs one pass over it however it was crafted.
const EMAIL_DOMAIN = /[\w-]{1,63}(?:\.[\w-]{1,63}){0,8}\.[a-z]{2,24}/iy;
const EMAIL_LOCAL_CHARACTER = /[\w.+-]/;

// A parameter after "?", "&", "#" or ";" (which also ends an HTML-escaped
// "&amp;"). In text (a page's URL, an element chain, a message), its value
// runs to the next of those, a space, a double quote or "<>": a URL a browser
// writes out has none of them in a value, and an element chain quotes its
// attributes, escaping a quote inside one as \". In a URL decoded from a
// parameter, only "?&#;" end a value: anything else was encoded in it.
const PARAM_IN_TEXT = /([?&#;])([^=&#?;\s"<>\\]+)=((?:\\.|[^?&#;\s"<>\\])*)/g;
const PARAM_IN_URL = /([?&#;])([^=&#?;]+)=([^?&#;]*)/g;
// A masked value, and the rest of it past a ";" or "?", which some servers
// read as part of it.
const MASKED = REDACTED.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const MASKED_REST_IN_TEXT = new RegExp(
  `=${MASKED}(?:\\\\.|[^&#\\s"<>\\\\])+`,
  "g",
);
const MASKED_REST_IN_URL = new RegExp(`=${MASKED}[^&#]+`, "g");
// A page whose own path is the token, inside quotes, as autocapture records a
// link's href; redactCredentialPaths finds one only where a URL starts.
const QUOTED_PAGE_TOKEN = pageTokenAfter(/["']/);
// The Briefing footer's one-click link to a setting
// (backend/data/user.py, generate_preference_link):
// /settings/account?f=<choice>&t=<token>. The token works without a session,
// and its name is too short to mask anywhere else (a YouTube link's `t` is a
// time).
const FOOTER_LINK_QUERY = /\/settings\/account\/?(\?[^#\s"<>]*)/gi;
const FOOTER_PARAM = /([?&;])([^=&;?]+)=([^&;?]+)/g;
// Text with none of these holds nothing to mask.
const MAY_HOLD_SECRET = /=|\/(?:link|share|api|org\/invite)\//i;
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

/**
 * Whether `text` holds an email address, raw or percent-encoded. Each layer
 * is read before the next is decoded, which turns a "+" (as in
 * `user+tag@example.com`) into a space.
 */
export function holdsEmailAddress(text: string) {
  let layer = text;
  for (let decodes = 0; ; decodes++) {
    if (holdsAddressAsIs(layer)) return true;
    const next = decode(layer);
    if (next === layer || decodes > MAX_DEPTH) return false;
    layer = next;
  }
}

function redact(text: string, depth: number): string {
  if (!MAY_HOLD_SECRET.test(text)) return text;
  const inURL = depth > 0;
  const masked = text
    .replace(
      FOOTER_LINK_QUERY,
      (link: string, query: string) =>
        link.slice(0, link.length - query.length) +
        query.replace(
          FOOTER_PARAM,
          (param: string, start: string, name: string) =>
            decode(name) === "t" ? `${start}${name}=${REDACTED}` : param,
        ),
    )
    .replace(
      inURL ? PARAM_IN_URL : PARAM_IN_TEXT,
      (_, start: string, name: string, value: string) =>
        `${start}${name}=${redactValue(name, value, depth)}`,
    )
    .replace(inURL ? MASKED_REST_IN_URL : MASKED_REST_IN_TEXT, `=${REDACTED}`)
    .replace(QUOTED_PAGE_TOKEN, `$1$2$3${REDACTED}`);
  return redactCredentialPaths(masked);
}

// A secret's value goes whole. Any other is read as a URL of its own, and it
// goes whole when an address is still in it after that.
function redactValue(name: string, value: string, depth: number) {
  if (!value || value === REDACTED) return value;
  if (isSecretName(name)) return REDACTED;
  const nested = redactNested(value, depth + 1);
  return holdsEmailAddress(nested) ? REDACTED : nested;
}

function isSecretName(name: string) {
  const decoded = decode(name);
  if (SECRET_IN_NAME.test(decoded)) return true;
  const words = decoded.replace(/([a-z\d])([A-Z])/g, "$1_$2").toLowerCase();
  if (EXACT_SECRET_NAMES.has(words)) return true;
  if (PUBLIC_NAMES.has(words)) return false;
  return words.split(/[^a-z\d]+/).some((word) => SECRET_WORDS.has(word));
}

// A value is masked where it shows a parameter or a path, and what is still
// encoded in it then is decoded and read the same way, until it decodes to
// nothing new. Only a read that masked more makes it encoded again, from that
// read, so a value with nothing to mask keeps its encoding.
function redactNested(value: string, depth: number): string {
  if (depth > MAX_DEPTH) return isPlain(value) ? value : REDACTED;
  const masked = MAY_HOLD_SECRET.test(value) ? redact(value, depth) : value;
  const decoded = decode(masked);
  if (decoded === masked) return masked;
  const inner = redactNested(decoded, depth + 1);
  if (inner === decoded) return masked;
  return inner === REDACTED ? REDACTED : encodeURIComponent(inner);
}

function isPlain(value: string) {
  return !MAY_HOLD_SECRET.test(value) && decode(value) === value;
}

function holdsAddressAsIs(text: string) {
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
  if (!text.includes("%") && !text.includes("+")) return text;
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
