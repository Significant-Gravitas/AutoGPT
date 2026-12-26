import type { CookieConsentReport } from "@/app/api/__generated__/models/cookieConsentReport";
import type { ConsentState } from "./consent";

// Global Privacy Control (https://globalprivacycontrol.org): a browser setting
// that asks every site not to sell or share the visitor's data. The app takes
// it as a marketing "no" that no Cookiebot answer overrides, stored or implied
// (outside every region Cookiebot asks in, it allows everything). Analytics
// and preferences still follow Cookiebot.

/** The request header a browser with GPC on sends with every request. */
export const GPC_REQUEST_HEADER = "sec-gpc";

/** What the account records for a browser with GPC on: a decline as of now. */
export const GPC_MARKETING_REPORT: CookieConsentReport = Object.freeze({
  marketing: false,
  answered_at: null,
});

/** Whether this browser has GPC on. False on the server. */
export function isGlobalPrivacyControlOn(): boolean {
  if (typeof navigator === "undefined") return false;
  const signal = (navigator as Navigator & { globalPrivacyControl?: unknown })
    .globalPrivacyControl;
  return signal === true;
}

/** Whether a request's `Sec-GPC` header turns GPC on: the spec's value is "1". */
export function isGlobalPrivacyControlHeader(
  value: string | null | undefined,
): boolean {
  return value?.trim() === "1";
}

/** `consent` with marketing taken back when GPC is on. */
export function withGlobalPrivacyControl(
  consent: ConsentState,
  gpc: boolean,
): ConsentState {
  if (!gpc || !consent.advertising) return consent;
  return { ...consent, advertising: false };
}
