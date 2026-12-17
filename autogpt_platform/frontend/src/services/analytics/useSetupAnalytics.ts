"use client";

import { redactURLSecrets } from "@/lib/url-secrets";
import { isCopilotPathname } from "@/lib/utils";
import { isConsentManagerConfigured } from "@/services/consent/consent";
import { useConsent } from "@/services/consent/useConsent";
import { usePathname, useSearchParams } from "next/navigation";
import { useEffect, useState } from "react";
import { environment } from "../environment";
import { resolveAnalyticsLoading } from "./loading-policy";

export function useSetupAnalytics(host: string) {
  const consent = useConsent();
  const pathname = usePathname();
  // The query too, because a page that arrives with a credential strips it with
  // `router.replace(pathname)`, which leaves the path where it was.
  const query = useSearchParams().toString();
  // Held until checked: Next writes a navigation's URL to history after rendering it.
  const [holdsCredential, setHoldsCredential] = useState(true);
  // Path and query only: a fragment dropped on the spot keeps the hold until the
  // next navigation, which is the safe way to be wrong.
  useEffect(() => setHoldsCredential(urlsCarryCredential()), [pathname, query]);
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

function urlsCarryCredential() {
  return [window.location.href, document.referrer].some((url) => {
    const withoutChatID = withoutChatSessionID(url);
    return redactURLSecrets(withoutChatID) !== withoutChatID;
  });
}

// The chat id in `/home?sessionId=` and `/copilot?sessionId=` is no credential,
// and masking it as one holds DataFast back on every visit that starts in a chat.
function withoutChatSessionID(url: string) {
  let parsed: URL;
  try {
    parsed = new URL(url);
  } catch {
    return url;
  }
  if (parsed.origin !== window.location.origin) return url;
  if (!isCopilotPathname(parsed.pathname)) return url;
  parsed.searchParams.delete("sessionId");
  return parsed.href;
}
