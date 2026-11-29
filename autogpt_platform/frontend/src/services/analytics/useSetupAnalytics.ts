"use client";

import { redactURLSecrets } from "@/lib/url-secrets";
import { isConsentManagerConfigured } from "@/services/consent/consent";
import { useConsent } from "@/services/consent/useConsent";
import { usePathname } from "next/navigation";
import { useEffect } from "react";
import { environment } from "../environment";
import { resolveAnalyticsLoading } from "./loading-policy";

export function useSetupAnalytics(host: string) {
  const consent = useConsent();
  // Re-renders on navigation, so DataFast loads once the visitor leaves a
  // page whose URL holds a credential.
  usePathname();
  const { googleTag, dataFast } = resolveAnalyticsLoading({
    host,
    isLocal: environment.isLocal(),
    isConsentManaged: isConsentManagerConfigured(),
    consent,
    pageHoldsCredential: pageHoldsCredential(),
  });

  useEffect(() => {
    if (!googleTag) return;

    // Google Analytics: feature usage signal (same as original implementation)
    performance.mark("mark_feature_usage", {
      detail: {
        feature: "custom-ga",
      },
    });
  }, [googleTag]);

  return {
    googleTagEnabled: googleTag,
    dataFastEnabled: dataFast,
  };
}

function pageHoldsCredential() {
  // Only the browser sees the whole URL, so the server never says no.
  if (typeof window === "undefined") return true;
  return [window.location.href, document.referrer].some(
    (url) => redactURLSecrets(url) !== url,
  );
}
