// Formats with a fixed prefix only: a bare long random string could as well be
// a commit SHA, a UUID or a file hash, and a warning on those would teach
// people to ignore it.
const SECRET_PATTERNS: RegExp[] = [
  // OpenAI project, service-account and admin keys, and Anthropic keys: the
  // prefix alone is distinctive, so any 20 key characters after it count.
  /\bsk-(?:proj|svcacct|admin|ant-[a-z]+\d+)-[A-Za-z0-9_-]{20,}/g,
  // GitHub classic and app tokens, including the stateless app installation
  // tokens (ghs_<app id>_<JWT>), then fine-grained tokens.
  /\bgh[pousr]_[A-Za-z0-9._-]{36,}/g,
  /\bgithub_pat_[A-Za-z0-9_]{22,}/g,
  // AWS access key IDs, long-lived (AKIA) and temporary (ASIA).
  /\b(?:AKIA|ASIA)[A-Z0-9]{16}\b/g,
  // Slack bot, user, refresh and app-level tokens (xoxb-, xoxp-, xoxe-,
  // xapp-, and the rotating xoxe.xoxb- / xoxe.xapp- forms).
  /\b(?:xox[abposre]|xapp)-\d+-[A-Za-z0-9-]{10,}/g,
  // Stripe live secret and restricted keys.
  /\b[sr]k_live_[A-Za-z0-9]{20,}/g,
  // Google API keys.
  /\bAIza[A-Za-z0-9_-]{35}/g,
  // PEM private keys: RSA, EC, OPENSSH, ENCRYPTED, PGP ... PRIVATE KEY.
  /-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----/g,
];

// Other sk- keys: the run of 20 letters and digits after the prefix keeps
// hyphenated words like "sk-learn-and-pandas-..." out. Checked in two steps,
// since a single regex backtracks quadratically on a long run of "sk-".
const OTHER_SK_KEY = /\bsk-[A-Za-z0-9_-]+/g;
const TWENTY_LETTERS_OR_DIGITS = /[A-Za-z0-9]{20}/;

// Placeholders and documentation keys ("sk-xxxxxxxx...", AWS's
// "AKIAIOSFODNN7EXAMPLE") are not secrets, and pasting a .env.example should
// not set off the warning.
const REPEATED_CHARACTER = /([A-Za-z0-9])\1{7}/;

function isPlaceholder(candidate: string): boolean {
  return REPEATED_CHARACTER.test(candidate) || candidate.includes("EXAMPLE");
}

function* findCandidates(text: string): Generator<string> {
  for (const pattern of SECRET_PATTERNS) {
    for (const match of text.matchAll(pattern)) yield match[0];
  }
  for (const match of text.matchAll(OTHER_SK_KEY)) {
    if (TWENTY_LETTERS_OR_DIGITS.test(match[0].slice(3))) yield match[0];
  }
}

/** True when the text holds something shaped like a known API key, token or
 *  private key. */
export function containsLikelySecret(text: string): boolean {
  for (const candidate of findCandidates(text)) {
    if (!isPlaceholder(candidate)) return true;
  }
  return false;
}

/** A key whose format names exactly one service we can save it for. */
export interface SaveableSecret {
  /** The provider the connection is saved under, as Integrations names it. */
  provider: string;
  /** The service as people know it, e.g. "OpenAI". */
  service: string;
  /** What the service calls it: "key" or "token". */
  noun: "key" | "token";
  /** The key itself, exactly as it appears in the text. */
  value: string;
}

// Only formats that name one service and work as an API key there. AWS key
// IDs need their secret too, Google keys serve several services, OpenAI admin
// keys only reach the admin API, and Anthropic's other sk-ant- keys are not
// API keys, so those keep the warning without the offer to save.
const SAVEABLE_PATTERNS: {
  pattern: RegExp;
  provider: string;
  service: string;
  noun: SaveableSecret["noun"];
}[] = [
  {
    pattern: /\bsk-(?:proj|svcacct)-[A-Za-z0-9_-]{20,}/g,
    provider: "openai",
    service: "OpenAI",
    noun: "key",
  },
  {
    pattern: /\bsk-ant-api\d+-[A-Za-z0-9_-]{20,}/g,
    provider: "anthropic",
    service: "Anthropic",
    noun: "key",
  },
  {
    pattern: /\b(?:ghp_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})/g,
    provider: "github",
    service: "GitHub",
    noun: "token",
  },
  // Bot tokens, which the Slack connection takes; not the rotating
  // "xoxe.xoxb-" form, which expires within hours.
  {
    pattern: /(?<![.\w])xoxb-\d+-[A-Za-z0-9-]{10,}/g,
    provider: "slack",
    service: "Slack",
    noun: "token",
  },
  {
    pattern: /\b[sr]k_live_[A-Za-z0-9]{20,}/g,
    provider: "stripe",
    service: "Stripe",
    noun: "key",
  },
];

/** Every key in the text that can be saved as a connection, in the order they
 *  appear. Each is the whole match: "-" and "_" belong to these keys'
 *  alphabets, so a key may well end in one. */
export function findSaveableSecrets(
  text: string,
): { secret: SaveableSecret; index: number }[] {
  return SAVEABLE_PATTERNS.flatMap(({ pattern, ...service }) =>
    Array.from(text.matchAll(pattern), (match) => ({
      secret: { ...service, value: match[0] },
      index: match.index,
    })),
  )
    .filter(({ secret }) => !isPlaceholder(secret.value))
    .sort((a, b) => a.index - b.index);
}

/** The first key in the text that can be saved as a connection, or null. */
export function findSaveableSecret(text: string): SaveableSecret | null {
  return findSaveableSecrets(text)[0]?.secret ?? null;
}
