"use client";

import { redactURLSecrets } from "@/lib/url-secrets";
import { isConsentManagerConfigured } from "@/services/consent/consent";
import { useConsent } from "@/services/consent/useConsent";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { environment } from "../environment";
import { resolveAnalyticsLoading } from "./loading-policy";

export function useSetupAnalytics(host: string) {
  const consent = useConsent();
  const pathname = usePathname();
  // Held until checked: Next writes a navigation's URL to history after rendering it.
  const [holdsCredential, setHoldsCredential] = useState(true);
  useEffect(() => setHoldsCredential(pageHoldsCredential()), [pathname]);
  const { googleTag, dataFast } = resolveAnalyticsLoading({
    host,
    isLocal: environment.isLocal(),
    isConsentManaged: isConsentManagerConfigured(),
    consent,
    pageHoldsCredential: holdsCredential,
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
  return [window.location.href, document.referrer].some(
    (url) => redactURLSecrets(url) !== url,
  );
}
