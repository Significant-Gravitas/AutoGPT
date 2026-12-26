import {
  getConsentAnswer,
  isConsentManagerConfigured,
  NO_CONSENT,
  subscribeToConsent,
  type ConsentState,
} from "@/services/consent/consent";
import { isGlobalPrivacyControlOn } from "@/services/consent/global-privacy-control";
import { DATA_LAYER_NAME } from "./gtag";

// How long the tag holds its first hit for the banner's stored answer, so a
// returning visitor's first page view already carries it.
const WAIT_FOR_UPDATE_MS = 500;

// Consent Mode v2 defaults, rendered as a beforeInteractive script ahead of
// Cookiebot and the Google tag. Google treats a signal without a default as
// not denied, so all seven get one. Every signal that needs consent starts
// denied for every visitor until Cookiebot has their answer; the updates come
// from followConsentForGoogleTag below. security_storage covers storage the
// service needs (Cookiebot's "necessary" category), so it is always granted
// and never updated. There is deliberately no `region` split:
// the vendored public/gtag.js has the location of the machine that downloaded
// it baked in and uses that instead of looking the visitor up, so every
// visitor would match the same region. The shim stays local so it doesn't
// define window.gtag: that global is how the rest of the app knows the tag
// itself loaded.
export function buildConsentDefaultsScript(): string {
  return [
    `window['${DATA_LAYER_NAME}'] = window['${DATA_LAYER_NAME}'] || [];`,
    `(function(){`,
    `function gtag(){window['${DATA_LAYER_NAME}'].push(arguments);}`,
    `gtag('consent','default',${JSON.stringify({
      ad_storage: "denied",
      ad_user_data: "denied",
      ad_personalization: "denied",
      analytics_storage: "denied",
      functionality_storage: "denied",
      personalization_storage: "denied",
      security_storage: "granted",
      wait_for_update: WAIT_FOR_UPDATE_MS,
    })});`,
    // Carries the ad click ID across pages in the URL while cookies are denied.
    `gtag('set','url_passthrough',true);`,
    `})();`,
  ].join("\n");
}

type Signal = "granted" | "denied";

function signal(granted: boolean): Signal {
  return granted ? "granted" : "denied";
}

export function buildConsentUpdate(consent: ConsentState) {
  const ads = signal(consent.advertising);
  const preferences = signal(consent.preferences);
  return {
    analytics_storage: signal(consent.analytics),
    ad_storage: ads,
    ad_user_data: ads,
    ad_personalization: ads,
    functionality_storage: preferences,
    personalization_storage: preferences,
  };
}

/**
 * Sends the visitor's answer to the Google tag as a Consent Mode update, now
 * and whenever it changes. Cookiebot's own Consent Mode integration sends the
 * same signals from the same categories (preferences maps to functionality and
 * personalization); this keeps a denial reaching the tag even if that
 * integration is switched off in the Cookiebot admin. Until there is an answer the denied
 * defaults stand; an answer Cookiebot later withdraws is sent as a denial.
 * With Global Privacy Control on, that integration still pushes Cookiebot's
 * own answer (marketing granted for an implied "-1" or an accept) before each
 * consent event, so the update is sent again on every event to land after it.
 * Returns the unsubscribe.
 */
export function followConsentForGoogleTag(): () => void {
  if (typeof window === "undefined" || !isConsentManagerConfigured()) {
    return () => {};
  }
  let sent: string | null = null;

  function sync() {
    const answer = getConsentAnswer() ?? (sent ? NO_CONSENT : null);
    if (!answer) return;
    const update = buildConsentUpdate(answer);
    const key = JSON.stringify(update);
    if (key === sent && !isGlobalPrivacyControlOn()) return;
    sent = key;
    queueGtagCommand("consent", "update", update);
  }

  sync();
  return subscribeToConsent(sync);
}

// Queued straight onto the dataLayer so the update lands whether or not the
// tag has loaded yet. gtag.js only runs entries that are real `arguments`
// objects, hence the rest parameter goes unused.
function queueGtagCommand(..._command: unknown[]) {
  const scope = window as unknown as Record<string, unknown[] | undefined>;
  const dataLayer = (scope[DATA_LAYER_NAME] ??= []);
  // eslint-disable-next-line prefer-rest-params -- gtag.js only runs real `arguments` objects
  dataLayer.push(arguments);
}
