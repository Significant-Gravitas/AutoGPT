// This file configures the initialization of Sentry on the client.
// The config you add here will be used whenever a users loads a page in their browser.
// https://docs.sentry.io/platforms/javascript/guides/nextjs/

import { isLoggedRequestFailure } from "@/app/api/mutators/request-failure-log";
import { reloadOnUnhandledChunkLoadError } from "@/lib/chunk-load-reload";
import { toleratePageTranslators } from "@/lib/page-translator-guard";
import {
  CLIENT_IGNORE_ERRORS,
  isDataFastTrackingFailure,
  isFromBot,
  isHandledTransientFailure,
  isInjectedIframeProbe,
  isNextRSCNavigationFallback,
  isPostHogResetConsentWarning,
  SENTRY_DATA_COLLECTION,
  stripLogUserPII,
  stripSpanDataPII,
  stripSpanPII,
  stripUserPII,
  tagDeploySkew,
} from "@/lib/sentry-filters";
import { getSentryTunnelURL } from "@/lib/sentry-tunnel";
import { redactEventURLs, redactSpanURLs } from "@/lib/sentry-url-redaction";
import { createPostHogSentryProcessor } from "@/services/analytics/sentry-posthog";
import { environment } from "@/services/environment";
import * as Sentry from "@sentry/nextjs";

const dsn = environment.getSentryDSN();
const mirrorSentryEvent = createPostHogSentryProcessor(dsn);

initSentryOnce({
  dsn,

  environment: environment.getSentryEnvironment(),

  enabled: Boolean(dsn),

  // The tunnel is same-origin, so fetch would attach our cookies to every envelope.
  tunnel: getSentryTunnelURL(dsn),
  transportOptions: { fetchOptions: { credentials: "omit" } },

  ignoreErrors: CLIENT_IGNORE_ERRORS,

  // Errors are reported without consent (legitimate interest), so they carry
  // the user id only: no email, and Sentry is told not to infer the IP address.
  dataCollection: SENTRY_DATA_COLLECTION,

  // Only errors carry a stack trace, so a console warning or captured message
  // neither opens a new issue group nor marks the session as errored.
  attachStacktrace: false,

  // Send spans inside their transaction, which beforeSendTransaction and the
  // span filters below are written for; streamed spans would skip them.
  traceLifecycle: "static",

  // Next's handled RSC fetch fallback reaches us only through console capture
  // and falls back to a full navigation, so it is noise (BUILDER-3QB).
  // Crawlers render our pages too; what breaks for them is not a user's bug.
  // A failed API request the request logger reports, titled by its route,
  // would otherwise arrive again from the HttpClient integration (BUILDER-95D).
  // Some browsers inject a script that logs every cross-origin iframe it may
  // not read (BUILDER-943). posthog-js warns on every consented sign-out that
  // reset() dropped the opt-in, which we give straight back (BUILDER-9A7).
  // DataFast's script logs every beacon an ad blocker or DataFast refused. A
  // fetch our code caught after the network dropped is not a bug; minified
  // frames and per-browser messages would open a new issue for each. URLs are
  // masked last: the request logger's match needs the URL as it was requested.
  beforeSend(event, hint) {
    stripSpanPII(stripUserPII(event));
    if (isFromBot(navigator.userAgent)) return null;
    if (isLoggedRequestFailure(event)) return null;
    if (isInjectedIframeProbe(event)) return null;
    if (isPostHogResetConsentWarning(event)) return null;
    if (isDataFastTrackingFailure(event)) return null;
    if (isNextRSCNavigationFallback(event)) return null;
    if (isHandledTransientFailure(event, hint)) return null;
    // Mirror last: after our filters (an integration would run before
    // beforeSend) and on the stripped, URL-masked event, so PostHog never
    // gets an email, IP address or credential Sentry doesn't keep either.
    return mirrorSentryEvent(redactEventURLs(tagDeploySkew(event)));
  },
  beforeSendTransaction(event) {
    return isFromBot(navigator.userAgent)
      ? null
      : stripSpanPII(stripUserPII(redactEventURLs(event)));
  },
  beforeSendSpan: Sentry.withStaticSpan((span) =>
    redactSpanURLs(stripSpanDataPII(span)),
  ),
  beforeSendLog: stripLogUserPII,

  // Add optional integrations for additional features
  integrations: [
    // A new session on every navigation, not only on page load.
    Sentry.browserSessionIntegration({ lifecycle: "route" }),
    // Spans for performance.mark() and performance.measure().
    Sentry.userTimingIntegration(),
    Sentry.captureConsoleIntegration({ levels: ["fatal", "error", "warn"] }),
    Sentry.extraErrorDataIntegration(),
    Sentry.browserProfilingIntegration(),
    Sentry.httpClientIntegration(),
    Sentry.featureFlagsIntegration(),
    // Deprecation reports are browser platform notices about the web platform
    // itself (e.g. Chrome's "Attribution Reporting is deprecated"), not bugs in
    // our code, and they bury real issues. Crash and intervention reports still
    // come through.
    Sentry.reportingObserverIntegration({ types: ["crash", "intervention"] }),
    // Sentry.feedbackIntegration({
    //   // Additional SDK configuration goes in here, for example:
    //   colorScheme: "system",
    // }),
  ],

  // Define how likely traces are sampled. Adjust this value in production, or use tracesSampler for greater control.
  tracesSampleRate: 1,

  // Set `tracePropagationTargets` to control for which URLs trace propagation should be enabled
  tracePropagationTargets: [
    "localhost",
    "localhost:8006",
    /^https:\/\/dev\-builder\.agpt\.co\/api/,
    /^https:\/\/.*\.agpt\.co\/api/,
  ],

  // Setting this option to true will print useful information to the console while you're setting up Sentry.
  debug: false,

  // Profiling samples the main thread every 10 ms while a trace is running, so
  // profiling every session slowed every session down. 1 session in 10 is
  // profiled. Traces stay at 100%: the backend's traces_sampler follows the
  // browser's decision for the requests it receives.
  profileSessionSampleRate: 0.1,
  profileLifecycle: "trace",
});

reloadOnUnhandledChunkLoadError();
toleratePageTranslators();

export function onRouterTransitionStart(
  ...args: Parameters<typeof Sentry.captureRouterTransitionStart>
) {
  Sentry.captureRouterTransitionStart(...args);
}

// A crawler can write a page it loaded back into the same window, where every
// bundle, this one included, runs again. Our client is still running there, and
// a second init would start a second client beside it: both send a pageload,
// and the first reports the SDK's warning about the second (BUILDER-9B0).
// Only a client with our DSN counts, so one another script started never keeps
// our init, and its beforeSend scrubbing, from running. In `next dev`, a Fast
// Refresh that re-runs this file keeps the first init's options until a reload.
function initSentryOnce(options: Parameters<typeof Sentry.init>[0]) {
  const running = Sentry.getClient();
  if (running && running.getOptions().dsn === options.dsn) return;
  Sentry.init(options);
}
