import {
  PLANS,
  YEARLY_PRICE_FACTOR,
} from "@/components/molecules/PlanCard/plans";
import { hasConsentFor } from "@/services/consent/consent";
import { isGlobalPrivacyControlOn } from "@/services/consent/global-privacy-control";
import { environment } from "@/services/environment";
import { gtag } from "./gtag";

// One entry per conversion action in the Google Ads account. The action's
// label comes from NEXT_PUBLIC_GOOGLE_ADS_CONVERSION_LABELS so the account can
// be rewired without a code change. Next inlines the value at build time, so a
// new label still needs a rebuild.
export const ADS_CONVERSIONS = [
  "sign_up",
  "begin_checkout",
  "subscribe",
  "onboarding_complete",
  "top_up",
  "trial_started",
] as const;
export type AdsConversion = (typeof ADS_CONVERSIONS)[number];

interface ConversionOptions {
  value?: number;
  currency?: string;
  // Google Ads counts one conversion per transaction_id, so a refresh of the
  // page that fired it does not count twice.
  transactionID?: string;
  // Enhanced conversions: gtag hashes the address before it leaves the browser.
  email?: string;
}

/**
 * Whether the conversion is dealt with: sent to the tag, or deliberately not
 * sent because the browser has Global Privacy Control on, which no retry will
 * change. False when it should be tried again.
 */
export function trackAdsConversion(
  name: AdsConversion,
  options: ConversionOptions = {},
): boolean {
  if (isGlobalPrivacyControlOn()) return true;
  const params = conversionParams(name, options);
  if (!params) return false;
  return gtag("event", "conversion", params);
}

// gtag calls event_callback once the hit is out, but never when the tag is
// blocked or hasn't loaded, so the wait is capped.
export const CONVERSION_SEND_TIMEOUT_MS = 300;

// A conversion fired in the same tick as a full-page navigation is dropped
// with the page. Await this before leaving: it resolves once the tag reports
// the hit sent, when the timeout runs out, or straight away when nothing was
// sent. It never rejects.
export function trackAdsConversionBeforeNavigation(
  name: AdsConversion,
  options: ConversionOptions = {},
): Promise<void> {
  return new Promise((resolve) => {
    const params = conversionParams(name, options);
    if (!params) return resolve();
    const timeout = setTimeout(resolve, CONVERSION_SEND_TIMEOUT_MS);
    function sent() {
      clearTimeout(timeout);
      resolve();
    }
    if (!gtag("event", "conversion", { ...params, event_callback: sent }))
      sent();
  });
}

function conversionParams(
  name: AdsConversion,
  options: ConversionOptions,
): Record<string, unknown> | null {
  // With Global Privacy Control on, nothing goes to Google Ads.
  if (isGlobalPrivacyControlOn()) return null;
  const adsID = environment.getGoogleAdsID();
  if (!adsID) return null;
  const label = conversionLabels()[name];
  if (!label) return null;

  const params: Record<string, unknown> = { send_to: `${adsID}/${label}` };
  if (options.value !== undefined) {
    params.value = options.value;
    params.currency = options.currency ?? "USD";
  }
  // Identifiers ride along only on an affirmative yes. The aggregate
  // (cookieless) conversion still counts either way.
  if (mayReportIdentifiers()) {
    if (options.transactionID) params.transaction_id = options.transactionID;
    if (options.email) params.user_data = { email: options.email };
  }
  return params;
}

// An unanswered banner is not a yes. Consent Mode starts every visitor with
// ad_user_data denied, so treating "no answer" as consent would hand Google an
// email it was told to redact and leave the redaction up to the vendor, which
// is the dependency this gate exists to remove. Cookiebot's own answer
// (including "no consent required here") is what counts.
function mayReportIdentifiers(): boolean {
  return hasConsentFor("advertising");
}

// The labels come from a build-time env var; parse once per distinct value so
// a conversion doesn't re-split the string every time.
let cachedLabelsRaw: string | undefined;
let cachedLabels: Partial<Record<AdsConversion, string>> = {};

function conversionLabels(): Partial<Record<AdsConversion, string>> {
  const raw = environment.getGoogleAdsConversionLabels();
  if (raw !== cachedLabelsRaw) {
    cachedLabelsRaw = raw;
    cachedLabels = parseConversionLabels(raw);
  }
  return cachedLabels;
}

// Client-side navigations don't reload the tag, so the Ads destination gets
// its page views from the router. GA4 is left alone on purpose.
export function trackAdsPageView(path: string): boolean {
  if (isGlobalPrivacyControlOn()) return false;
  const adsID = environment.getGoogleAdsID();
  if (!adsID) return false;
  return gtag("event", "page_view", { send_to: adsID, page_path: path });
}

// "sign_up=AbCdEf,subscribe=GhIjKl" → { sign_up: "AbCdEf", subscribe: "GhIjKl" }
export function parseConversionLabels(
  raw: string,
): Partial<Record<AdsConversion, string>> {
  const labels: Partial<Record<AdsConversion, string>> = {};
  for (const part of raw.split(",")) {
    const [key, label] = part.split("=").map((piece) => piece.trim());
    if (isAdsConversion(key) && label) labels[key] = label;
  }
  return labels;
}

function isAdsConversion(value: string | undefined): value is AdsConversion {
  return ADS_CONVERSIONS.includes(value as AdsConversion);
}

// USD amount Stripe charges for a plan on the given cycle, for the
// conversion's value. Unknown plans (Team, contact sales) have no value.
export function getSubscriptionValue(
  plan: string | null,
  cycle: string | null,
): number | undefined {
  const definition = PLANS.find((candidate) => candidate.key === plan);
  const monthly = definition?.usdMonthly;
  if (!definition || monthly == null) return undefined;
  if (cycle !== "yearly") return roundUSD(monthly);
  // usdYearly is the amount Stripe actually charges wherever the surface knows
  // it; the factor is only the fallback the pricing cards compute from
  // (computePricing.ts). Bidding on the displayed number matters.
  return roundUSD(definition.usdYearly ?? monthly * YEARLY_PRICE_FACTOR * 12);
}

// Stripe amounts arrive in cents; Ads wants the major unit.
export function centsToUSD(cents: number | undefined): number | undefined {
  if (cents == null) return undefined;
  return roundUSD(cents / 100);
}

function roundUSD(amount: number): number {
  return Math.round(amount * 100) / 100;
}
