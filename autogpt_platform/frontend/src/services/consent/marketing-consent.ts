import type { CookieConsentReport } from "@/app/api/__generated__/models/cookieConsentReport";
import {
  getConsentAnswerIdentity,
  getCookiebotAnswer,
  isAwaitingCookiebotAnswer,
  isConsentAnswerUnconfirmed,
  isConsentManagerConfigured,
} from "./consent";
import { isOutOfRegionAnswer, readCookieConsentAnsweredAt } from "./cookiebot";

// The account's marketing answer, which the PostHog person carries as
// `marketing_consent` for the Meta Ads destination (backend
// data/cookie_consent.py, docs/engineering/tracking-plan.md).

// Open call (Nick, Toran): Cookiebot stores "-1" for a visitor outside every
// region its configuration asks in. They see no banner and every category is
// allowed; the account records this for marketing.
export const OUT_OF_REGION_MARKETING_CONSENT = true;

// When this page first read Cookiebot asking again over each stored answer it
// no longer accepts, signed in or not. Until the visitor answers, marketing is
// not allowed: a decline as of then, reported with that time however often
// and however much later it is sent.
const askingAgainSince = new Map<string, Date>();

export interface MarketingConsentReading {
  report: CookieConsentReport;
  /** Tells this answer from another: a new answer, even the same again, differs. */
  identity: string;
}

/**
 * What this browser reports for the account's marketing answer, or null to
 * report nothing: without a consent manager, while uc.js may still arrive and
 * withdraw a stored answer, and while the visitor hasn't answered. Read from
 * Cookiebot itself, never a Playwright build's analytics override. The one
 * place the platform reads the answer; another source would join here.
 */
export function readMarketingConsent(): MarketingConsentReading | null {
  if (typeof document === "undefined") return null;
  if (!isConsentManagerConfigured() || isConsentAnswerUnconfirmed()) {
    return null;
  }
  const identity = getConsentAnswerIdentity();
  const answer = getCookiebotAnswer();
  if (answer) {
    return {
      report: buildMarketingConsentReport(answer.marketing, document.cookie),
      identity: identity ?? "",
    };
  }
  if (isAwaitingCookiebotAnswer() && identity !== null) {
    return { report: askingAgain(identity), identity };
  }
  return null;
}

function askingAgain(identity: string): CookieConsentReport {
  const since = askingAgainSince.get(identity) ?? new Date();
  askingAgainSince.set(identity, since);
  return { marketing: false, answered_at: since };
}

export function forgetAskingAgainForTests(): void {
  askingAgainSince.clear();
}

/**
 * The report for an answer whose marketing choice is `marketing`, stored in
 * the `CookieConsent` cookie(s) of `cookieHeader`; the server builds it too.
 */
export function buildMarketingConsentReport(
  marketing: boolean,
  cookieHeader: string | null | undefined,
): CookieConsentReport {
  if (isOutOfRegionAnswer(cookieHeader)) {
    return { marketing: OUT_OF_REGION_MARKETING_CONSENT, answered_at: null };
  }
  return {
    marketing,
    answered_at: readCookieConsentAnsweredAt(cookieHeader, marketing),
  };
}
