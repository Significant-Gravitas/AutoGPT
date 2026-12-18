"use client";

import { usePostV1RecordCookieConsent } from "@/app/api/__generated__/endpoints/auth/auth";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { ImpersonationState } from "@/lib/impersonation";
import { useEffect } from "react";
import { subscribeToConsentAnswerPending } from "./consent";
import {
  forgetAskingAgainForTests,
  readMarketingConsent,
} from "./marketing-consent";

// What this page last reported, per user and answer. The backend keeps the
// account's answer, so a page reports each answer once.
let lastReported: string | null = null;

/**
 * Tells the backend this browser's Cookiebot marketing answer for the
 * signed-in user (marketing-consent.ts): once the user is known, and whenever
 * the answer changes. It goes to our backend, not PostHog, so it is sent
 * whatever the visitor said about analytics. Nothing while an admin acts as
 * someone else. A report that fails, as against a backend older than this
 * page, is sent again with the next answer or page.
 */
export function useReportMarketingConsent() {
  const { user } = useAuth();
  const userID = user?.id ?? null;
  const { mutate: record } = usePostV1RecordCookieConsent({
    // Taking marketing back reloads the page (ConsentWithdrawalReload); the
    // report must outlive it.
    request: { keepalive: true },
  });

  useEffect(() => {
    function reportAnswer() {
      // Read before the user is known too: the first read that finds
      // Cookiebot asking again sets the time its decline is reported with.
      const reading = readMarketingConsent();
      if (!userID || !reading || ImpersonationState.get()) return;
      const key = JSON.stringify([userID, reading.identity, reading.report]);
      if (lastReported === key) return;
      lastReported = key;
      record(
        { data: reading.report },
        {
          onError: () => {
            if (lastReported === key) lastReported = null;
          },
        },
      );
    }
    reportAnswer();
    // uc.js loading, the banner asking, an answer, and uc.js taken as blocked.
    return subscribeToConsentAnswerPending(reportAnswer);
  }, [userID, record]);
}

export function resetMarketingConsentReportForTests(): void {
  lastReported = null;
  forgetAskingAgainForTests();
}
