"use client";

import { redactURLSecrets } from "@/lib/url-secrets";
import { useConsent } from "@/services/consent/useConsent";
import { SpeedInsights } from "@vercel/speed-insights/next";
import type { ComponentProps } from "react";

type Vital = Parameters<
  NonNullable<ComponentProps<typeof SpeedInsights>["beforeSend"]>
>[0];

export function VercelSpeedInsights() {
  const { analytics } = useConsent();

  if (!analytics) {
    return null;
  }

  return <SpeedInsights beforeSend={maskVitalURL} />;
}

// Each vital names its page by URL, a reset link's token included.
function maskVitalURL(vital: Vital): Vital {
  return { ...vital, url: redactURLSecrets(vital.url) };
}
