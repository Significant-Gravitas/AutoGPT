import type { CookieConsentReport } from "@/app/api/__generated__/models/cookieConsentReport";
import { headers } from "next/headers";
import {
  isConsentManagerConfigured,
  NO_CONSENT,
  toConsentState,
  type ConsentCategory,
  type ConsentState,
} from "./consent";
import { parseCookieConsentHeader } from "./cookiebot";
import { buildMarketingConsentReport } from "./marketing-consent";

/** The visitor's consent as sent with the current request, for route handlers and server actions. */
export async function getRequestConsent(): Promise<ConsentState> {
  // The raw header rather than cookies(): that keeps only the last of two
  // same-named cookies, and the client weighs every copy.
  return readConsentFromCookieHeader((await headers()).get("cookie"));
}

export async function requestHasConsentFor(
  category: ConsentCategory,
): Promise<boolean> {
  return (await getRequestConsent())[category];
}

export function readConsentFromCookieHeader(
  cookieHeader: string | null | undefined,
): ConsentState {
  if (!isConsentManagerConfigured()) return NO_CONSENT;
  return toConsentState(parseCookieConsentHeader(cookieHeader));
}

/**
 * The marketing answer the current request's browser stored, as the account
 * records it (marketing-consent.ts), for the server contexts that set an
 * account up. Null without a consent manager or a stored answer, and when the
 * request can't be read: the answer must never stop an account being set up.
 * A stored answer Cookiebot is about to ask again over still reads as given
 * here; the page reports false once uc.js asks.
 */
export async function getRequestCookieConsentReport(): Promise<CookieConsentReport | null> {
  try {
    if (!isConsentManagerConfigured()) return null;
    const cookieHeader = (await headers()).get("cookie");
    const answer = parseCookieConsentHeader(cookieHeader);
    if (!answer) return null;
    return buildMarketingConsentReport(answer.marketing, cookieHeader);
  } catch {
    return null;
  }
}
