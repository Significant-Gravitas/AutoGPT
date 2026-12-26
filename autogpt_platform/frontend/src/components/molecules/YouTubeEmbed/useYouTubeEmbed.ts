"use client";

import { useState } from "react";
import { openConsentSettings } from "@/services/consent/consent";
import {
  useConsent,
  useConsentManagerConfigured,
  useConsentManagerStatus,
  useGlobalPrivacyControl,
} from "@/services/consent/useConsent";
import { getYouTubeLinks } from "./helpers";

export function useYouTubeEmbed(url: string) {
  const consent = useConsent();
  const managerStatus = useConsentManagerStatus();
  // Without a consent banner (self-hosted installs) the viewer can load a
  // video on purpose after reading the notice. The choice covers that one
  // video only, so switching to another asks again.
  const [loadedVideoId, setLoadedVideoId] = useState<string | null>(null);

  const { videoId, embedUrl, watchUrl } = getYouTubeLinks(url);
  // With a banner configured, consent only ever comes from it, even while
  // its script loads or after a blocker stopped it. With Global Privacy
  // Control on, no answer in the banner allows marketing, so the viewer loads
  // each video on purpose instead, as without a banner.
  const hasConsentBanner = useConsentManagerConfigured();
  const globalPrivacyControl = useGlobalPrivacyControl();
  const bannerCanAllow = hasConsentBanner && !globalPrivacyControl;
  const loadedOnRequest =
    !bannerCanAllow && videoId !== null && loadedVideoId === videoId;

  function loadVideo() {
    setLoadedVideoId(videoId);
  }

  return {
    videoId,
    embedUrl,
    watchUrl,
    showPlayer: consent.advertising || loadedOnRequest,
    canLoadOnce: !bannerCanAllow && videoId !== null,
    // The banner can be opened from the notice (a blocker may have stopped it).
    canAllowHere:
      videoId !== null && bannerCanAllow && managerStatus !== "unavailable",
    settingsReady: managerStatus === "ready",
    openSettings: openConsentSettings,
    loadVideo,
  };
}
