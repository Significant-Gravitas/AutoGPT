import {
  deleteCookie,
  readCookieNames,
  removeStorageKeys,
} from "./browser-storage";
import {
  getConsentAnswer,
  getConsentAnswerIdentity,
  getCookiebotAnswer,
  isConsentAnswerUnconfirmed,
  subscribeToConsentAnswerPending,
  toConsentState,
  type ConsentCategory,
  type ConsentState,
} from "./consent";

// The stored answer whose leftovers were last deleted, and the categories
// deleted for it. Global Privacy Control can decline marketing without a new
// answer, so the categories say whether that decline was cleaned too.
const CLEANED_ANSWER_KEY = "agpt_consent_cleanup";

interface CleanedAnswer {
  identity: string;
  declined: ConsentCategory[];
}

interface Tracker {
  category: ConsentCategory;
  matches: (name: string) => boolean;
}

// What the third-party scripts behind each category leave in cookies and web
// storage: the Google tag's GA4 and Google Ads entries (`_gcl_ls` among them),
// and DataFast's visitor, session and page-view state. PostHog's storage is
// handled in providers/posthog/posthog-consent.ts.
const TRACKERS: readonly Tracker[] = [
  {
    category: "analytics",
    matches: (name) =>
      name === "_ga" || name.startsWith("_ga_") || name.startsWith("datafast_"),
  },
  {
    category: "advertising",
    matches: (name) => name.startsWith("_gcl_"),
  },
];

/**
 * Deletes what the trackers of every category the visitor's answer lacks
 * left in the browser, once per answer. The cookies live on `.agpt.co`, shared
 * with agpt.co, where Cookiebot keeps a separate answer: deleting on every
 * page load would keep taking what the visitor allowed there. So an answer
 * given on this page always cleans, and one found on load cleans only the
 * categories it has not cleaned yet (Global Privacy Control can decline
 * marketing later without a new answer). Nothing goes while the answer is pending or only the
 * stored cookie's until uc.js confirms it, nor without a consent manager.
 * Returns the unsubscribe.
 */
export function followConsentForTrackerCookies(): () => void {
  // uc.js starts without a response and then reads the stored answer, so an
  // answer appearing is not one given on this page; a new stored answer is.
  let previousIdentity = getConsentAnswerIdentity();
  let previousAnswer: ConsentState | null = null;

  function sync() {
    if (isConsentAnswerUnconfirmed()) return;
    const answer = getConsentAnswer();
    const identity = getConsentAnswerIdentity();
    const answeredOnThisPage =
      identity !== previousIdentity || isChangedAnswer(previousAnswer, answer);
    previousIdentity = identity;
    previousAnswer = answer;
    if (!answer) return;

    const declined = TRACKERS.filter(({ category }) => !answer[category]);
    const cleaned =
      !answeredOnThisPage && identity ? readCleanedCategories(identity) : [];
    const toForget = declined.filter(
      ({ category }) => !cleaned.includes(category),
    );
    if (toForget.length === 0) return;
    forgetTrackers(toForget);
    if (identity) {
      const categories = declined.map(({ category }) => category);
      rememberCleanedAnswer({ identity, declined: categories });
    }
  }

  sync();
  return subscribeToConsentAnswerPending(sync);
}

// A withdrawal Cookiebot reports before it stores the new answer.
function isChangedAnswer(
  previous: ConsentState | null,
  next: ConsentState | null,
): boolean {
  if (!previous || !next) return false;
  return (
    previous.analytics !== next.analytics ||
    previous.advertising !== next.advertising
  );
}

function forgetTrackers(declined: Tracker[]) {
  const matches = (name: string) =>
    declined.some((tracker) => tracker.matches(name));
  readCookieNames().filter(matches).forEach(deleteCookie);
  removeStorageKeys(() => window.localStorage, matches);
  removeStorageKeys(() => window.sessionStorage, matches);
}

// The categories whose leftovers were already deleted for this answer.
function readCleanedCategories(identity: string): ConsentCategory[] {
  const cleaned = readCleanedAnswer();
  return cleaned?.identity === identity ? cleaned.declined : [];
}

function readCleanedAnswer(): CleanedAnswer | null {
  let stored: string | null;
  try {
    stored = window.localStorage.getItem(CLEANED_ANSWER_KEY);
  } catch {
    return null;
  }
  if (!stored) return null;
  return parseCleanedAnswer(stored) ?? readLegacyCleanedAnswer(stored);
}

function parseCleanedAnswer(stored: string): CleanedAnswer | null {
  try {
    const parsed: unknown = JSON.parse(stored);
    if (!parsed || typeof parsed !== "object") return null;
    const { identity, declined } = parsed as Record<string, unknown>;
    if (typeof identity !== "string" || !Array.isArray(declined)) return null;
    const categories = declined.filter(
      (category): category is ConsentCategory =>
        TRACKERS.some((tracker) => tracker.category === category),
    );
    return { identity, declined: categories };
  } catch {
    return null;
  }
}

// A marker written before Global Privacy Control counted is the bare
// identity: its cleanup followed Cookiebot's answer alone.
function readLegacyCleanedAnswer(identity: string): CleanedAnswer {
  const cookiebot = toConsentState(getCookiebotAnswer());
  const declined = TRACKERS.filter(({ category }) => !cookiebot[category]).map(
    ({ category }) => category,
  );
  return { identity, declined };
}

function rememberCleanedAnswer(cleaned: CleanedAnswer) {
  try {
    window.localStorage.setItem(CLEANED_ANSWER_KEY, JSON.stringify(cleaned));
  } catch {
    // Storage blocked: the next page load cleans again.
  }
}
