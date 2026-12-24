"use client";

import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import { SentryUserTracker } from "@/components/monitor/SentryUserTracker";
import { BackendAPIProvider } from "@/lib/autogpt-server-api/context";
import { getQueryClient } from "@/lib/react-query/queryClient";
import { useClearOnAccountChange } from "@/lib/react-query/useClearOnAccountChange";
import CredentialsProvider from "@/providers/agent-credentials/credentials-provider";
import OnboardingProvider from "@/providers/onboarding/onboarding-provider";
import OrgTeamProvider from "@/providers/org-team/OrgTeamProvider";
import {
  PostHogPageViewTracker,
  PostHogProvider,
  PostHogUserTracker,
} from "@/providers/posthog/posthog-provider";
import { AdsConversionTracker } from "@/services/analytics/AdsConversionTracker";
import { AttributionReporter } from "@/services/analytics/AttributionReporter";
import { MarketingConsentReporter } from "@/services/consent/MarketingConsentReporter";
import { PwCookiebot } from "@/services/consent/PwCookiebot";
import { FeatureFlagProvider } from "@/services/feature-flags/feature-flag-provider";
import { QueryClientProvider } from "@tanstack/react-query";
import { MotionConfig } from "framer-motion";
import { ThemeProvider } from "next-themes";
import { NuqsAdapter } from "nuqs/adapters/next/app";
import { Suspense, type ReactNode } from "react";

interface Props {
  children: ReactNode;
}

export function Providers({ children }: Props) {
  const queryClient = getQueryClient();
  useClearOnAccountChange(queryClient);
  return (
    // Framer Motion follows the OS "reduce motion" setting everywhere: it
    // drops transform and layout animations and keeps opacity and colour.
    <MotionConfig reducedMotion="user">
      <QueryClientProvider client={queryClient}>
        <NuqsAdapter>
          <PostHogProvider>
            <BackendAPIProvider>
              {/* First, so uc.js is on the page before anything below
                  subscribes to it, as the layout's own is. */}
              <PwCookiebot />
              {/* All of these read useSearchParams (directly or via useAuth), which
                  bails out of static rendering unless it sits under Suspense. */}
              <Suspense fallback={null}>
                <SentryUserTracker />
                <PostHogUserTracker />
                <AttributionReporter />
                <MarketingConsentReporter />
                <AdsConversionTracker />
                <PostHogPageViewTracker />
              </Suspense>
              <FeatureFlagProvider>
                <OrgTeamProvider>
                  <CredentialsProvider>
                    <OnboardingProvider>
                      <ThemeProvider
                        attribute="data-theme"
                        forcedTheme="light"
                        disableTransitionOnChange
                      >
                        <TooltipProvider>{children}</TooltipProvider>
                      </ThemeProvider>
                    </OnboardingProvider>
                  </CredentialsProvider>
                </OrgTeamProvider>
              </FeatureFlagProvider>
            </BackendAPIProvider>
          </PostHogProvider>
        </NuqsAdapter>
      </QueryClientProvider>
    </MotionConfig>
  );
}
