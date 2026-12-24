// Everything Cookiebot-specific lives in this file and the consent module
// around it; the rest of the app only sees `ConsentState`.
// https://www.cookiebot.com/en/developer/

export const COOKIEBOT_CONSENT_COOKIE = "CookieConsent";
export const COOKIEBOT_SCRIPT_URL = "https://consent.cookiebot.com/uc.js";
export const COOKIEBOT_SCRIPT_ID = "Cookiebot";

// OnAccept/OnDecline also fire on page load for a visitor who answered on an
// earlier visit; OnConsentReady fires once the stored state is known.
export const COOKIEBOT_CONSENT_EVENTS = [
  "CookiebotOnConsentReady",
  "CookiebotOnAccept",
  "CookiebotOnDecline",
  "CookiebotOnLoad",
] as const;

// Fired when the banner is about to ask, i.e. the visitor has no answer yet.
// A visitor outside every consent region gets no banner and no such event.
export const COOKIEBOT_DIALOG_EVENTS = [
  "CookiebotOnDialogInit",
  "CookiebotOnDialogDisplay",
] as const;

export interface CookiebotConsent {
  necessary: boolean;
  preferences: boolean;
  statistics: boolean;
  marketing: boolean;
}

interface CookiebotAPI {
  consent: CookiebotConsent;
  consented: boolean;
  declined: boolean;
  hasResponse: boolean;
  renew: () => void;
}

declare global {
  interface Window {
    Cookiebot?: CookiebotAPI;
  }
}

/**
 * The script tag carries `id="Cookiebot"`, and browsers expose elements by id
 * on `window`, so until uc.js replaces it `window.Cookiebot` is that element.
 * Only an object with the API's methods counts as the loaded consent manager.
 */
export function getCookiebotAPI(): CookiebotAPI | null {
  if (typeof window === "undefined") return null;
  const candidate: unknown = window.Cookiebot;
  if (
    typeof candidate === "object" &&
    candidate !== null &&
    "renew" in candidate &&
    typeof candidate.renew === "function"
  ) {
    return candidate as CookiebotAPI;
  }
  return null;
}

const ALL_GRANTED: CookiebotConsent = {
  necessary: true,
  preferences: true,
  statistics: true,
  marketing: true,
};

const NECESSARY_ONLY: CookiebotConsent = {
  necessary: true,
  preferences: false,
  statistics: false,
  marketing: false,
};

// Cookiebot writes "-1" when the visitor is outside every region its
// configuration requires consent for (all categories accepted), and older
// versions wrote "0" for "declined, necessary cookies only".
const NO_CONSENT_REQUIRED = "-1";
const LEGACY_DECLINED = "0";

// The answer itself is a JavaScript object literal, not JSON, usually
// URL-encoded:
// {stamp:'…',necessary:true,preferences:false,statistics:true,marketing:false,method:'explicit',ver:1,utc:1724770548958,region:'de'}
// Newer versions nest more objects inside it (e.g. consentmode:{…}), which can
// repeat the category names, so only top-level keys count.
const KEY_PATTERN = /^\s*([A-Za-z_$][\w$]*)\s*:([\s\S]*)$/;

const CATEGORIES = ["preferences", "statistics", "marketing"] as const;

/**
 * Parses the `CookieConsent` cookie Cookiebot stores the visitor's answer in.
 * Returns null when there is no usable answer, which callers treat as "only
 * necessary cookies".
 */
export function parseCookieConsent(
  raw: string | null | undefined,
): CookiebotConsent | null {
  if (!raw) return null;
  const value = decodeCookieValue(raw).trim();

  if (value === NO_CONSENT_REQUIRED) return ALL_GRANTED;
  if (value === LEGACY_DECLINED) return NECESSARY_ONLY;
  if (!value.startsWith("{") || !value.endsWith("}")) return null;

  const entries = readTopLevelEntries(value.slice(1, -1));
  if (!entries) return null;
  if (!CATEGORIES.some((category) => entries.has(category))) return null;

  // A key repeated at the top level only grants when every copy does.
  const granted = (category: (typeof CATEGORIES)[number]) =>
    entries.get(category)?.every((entry) => entry === "true") ?? false;

  return {
    necessary: true,
    preferences: granted("preferences"),
    statistics: granted("statistics"),
    marketing: granted("marketing"),
  };
}

/**
 * Reads every `CookieConsent` entry in a Cookie header or `document.cookie`.
 * A host-only cookie left beside a domain-wide one after a domain change
 * sends both; the client and the server both resolve that to whatever every
 * copy agrees on, so a stale copy can only ever deny.
 */
export function parseCookieConsentHeader(
  cookieHeader: string | null | undefined,
): CookiebotConsent | null {
  const answers = readCookieConsentValues(cookieHeader).map(parseCookieConsent);

  if (!answers.some(Boolean)) return null;
  return answers.reduce<CookiebotConsent>(
    (combined, answer) => {
      const next = answer ?? NECESSARY_ONLY;
      return {
        necessary: true,
        preferences: combined.preferences && next.preferences,
        statistics: combined.statistics && next.statistics,
        marketing: combined.marketing && next.marketing,
      };
    },
    { ...ALL_GRANTED },
  );
}

/**
 * Tells one stored answer from another: its consent ID (`stamp`) and the time
 * it was given (`utc`), which change whenever the visitor answers again.
 * Null without a stored answer.
 */
export function readCookieConsentIdentity(
  cookieHeader: string | null | undefined,
): string | null {
  const values = readCookieConsentValues(cookieHeader);
  if (values.length === 0) return null;
  return values.map(identifyAnswer).join("|");
}

/**
 * When the visitor gave the stored answer whose marketing choice is
 * `marketing`: the top-level `utc` (epoch milliseconds) of the latest copy
 * that makes that choice, so a stale copy lends the answer no time of its
 * own. Null when none has one, as for "-1" and the legacy "0", answers
 * Cookiebot gave for the visitor.
 */
export function readCookieConsentAnsweredAt(
  cookieHeader: string | null | undefined,
  marketing: boolean,
): Date | null {
  const times = readCookieConsentValues(cookieHeader)
    .filter(
      (raw) => (parseCookieConsent(raw)?.marketing ?? false) === marketing,
    )
    .map(readAnsweredAt)
    .filter((time): time is number => time !== null);
  return times.length > 0 ? new Date(Math.max(...times)) : null;
}

/**
 * Whether the stored answer is "-1": the visitor is outside every region
 * Cookiebot's configuration asks in, so it allowed everything without asking.
 */
export function isOutOfRegionAnswer(
  cookieHeader: string | null | undefined,
): boolean {
  const values = readCookieConsentValues(cookieHeader);
  return (
    values.length > 0 &&
    values.every((raw) => decodeCookieValue(raw).trim() === NO_CONSENT_REQUIRED)
  );
}

// The latest time both a Date and the backend's datetime can hold.
const LATEST_ANSWER_TIME = Date.UTC(9999, 11, 31, 23, 59, 59, 999);

function readAnsweredAt(raw: string): number | null {
  const value = decodeCookieValue(raw).trim();
  if (!value.startsWith("{") || !value.endsWith("}")) return null;
  const utc = readTopLevelEntries(value.slice(1, -1))?.get("utc")?.[0];
  const time = utc === undefined ? Number.NaN : Number(utc);
  return time > 0 && time <= LATEST_ANSWER_TIME ? time : null;
}

function readCookieConsentValues(
  cookieHeader: string | null | undefined,
): string[] {
  if (!cookieHeader) return [];
  const prefix = `${COOKIEBOT_CONSENT_COOKIE}=`;
  return cookieHeader
    .split(";")
    .map((part) => part.trim())
    .filter((part) => part.startsWith(prefix))
    .map((part) => part.slice(prefix.length));
}

// An answer without a stamp or time ("-1", the legacy "0") is its own identity.
function identifyAnswer(raw: string): string {
  const value = decodeCookieValue(raw).trim();
  if (!value.startsWith("{") || !value.endsWith("}")) return value;
  const entries = readTopLevelEntries(value.slice(1, -1));
  const stamp = entries?.get("stamp")?.[0];
  const utc = entries?.get("utc")?.[0];
  return stamp || utc ? `${stamp ?? ""}@${utc ?? ""}` : value;
}

// Splits the object literal's body on the commas outside nested objects,
// arrays and quoted strings. Returns null when the braces or quotes do not
// balance.
function readTopLevelEntries(body: string): Map<string, string[]> | null {
  const parts: string[] = [];
  let depth = 0;
  let quote: string | null = null;
  let start = 0;

  for (let index = 0; index < body.length; index++) {
    const char = body[index];
    if (quote) {
      if (char === "\\") index++;
      else if (char === quote) quote = null;
    } else if (char === "'" || char === '"') {
      quote = char;
    } else if (char === "{" || char === "[") {
      depth++;
    } else if (char === "}" || char === "]") {
      depth--;
      if (depth < 0) return null;
    } else if (char === "," && depth === 0) {
      parts.push(body.slice(start, index));
      start = index + 1;
    }
  }
  if (quote || depth !== 0) return null;
  parts.push(body.slice(start));

  const entries = new Map<string, string[]>();
  for (const part of parts) {
    const match = KEY_PATTERN.exec(part);
    if (!match) continue;
    const [, key, entry] = match;
    entries.set(key, [...(entries.get(key) ?? []), unquote(entry.trim())]);
  }
  return entries;
}

function unquote(entry: string): string {
  return /^(['"]).*\1$/.test(entry) ? entry.slice(1, -1) : entry;
}

function decodeCookieValue(raw: string): string {
  try {
    return decodeURIComponent(raw);
  } catch {
    return raw;
  }
}
