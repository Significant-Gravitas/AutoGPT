import type { CookieConsentReport } from "@/app/api/__generated__/models/cookieConsentReport";
import { headers } from "next/headers";
import {
  getCookiebotCBID,
  NO_CONSENT,
  toConsentState,
  type ConsentCategory,
  type ConsentState,
} from "./consent";
import { parseCookieConsentHeader } from "./cookiebot";
import {
  GPC_MARKETING_REPORT,
  GPC_REQUEST_HEADER,
  isGlobalPrivacyControlHeader,
  withGlobalPrivacyControl,
} from "./global-privacy-control";
import { buildMarketingConsentReport } from "./marketing-consent";

/** The visitor's consent as sent with the current request, for route handlers and server actions. */
export async function getRequestConsent(): Promise<ConsentState> {
  // The raw header rather than cookies(): that keeps only the last of two
  // same-named cookies, and the client weighs every copy.
  const requestHeaders = await headers();
  return readConsentFromCookieHeader(
    requestHeaders.get("cookie"),
    requestHeaders.get(GPC_REQUEST_HEADER),
  );
}

export async function requestHasConsentFor(
  category: ConsentCategory,
): Promise<boolean> {
  return (await getRequestConsent())[category];
}

/** The consent a request's `Cookie` and `Sec-GPC` headers carry. */
export function readConsentFromCookieHeader(
  cookieHeader: string | null | undefined,
  gpcHeader?: string | null,
): ConsentState {
  if (!getCookiebotCBID(cookieHeader)) return NO_CONSENT;
  return withGlobalPrivacyControl(
    toConsentState(parseCookieConsentHeader(cookieHeader)),
    isGlobalPrivacyControlHeader(gpcHeader),
  );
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
    const requestHeaders = await headers();
    const cookieHeader = requestHeaders.get("cookie");
    if (!getCookiebotCBID(cookieHeader)) return null;
    if (isGlobalPrivacyControlHeader(requestHeaders.get(GPC_REQUEST_HEADER))) {
      return { ...GPC_MARKETING_REPORT };
    }
    const answer = parseCookieConsentHeader(cookieHeader);
    if (!answer) return null;
    return buildMarketingConsentReport(answer.marketing, cookieHeader);
  } catch {
    return null;
  }
}
