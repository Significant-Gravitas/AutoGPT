"use client";

import { DEFAULT_SEARCH_TERMS } from "@/app/(platform)/marketplace/components/HeroSection/helpers";
import * as Sentry from "@sentry/nextjs";
import type { FeatureFlagsIntegration } from "@sentry/nextjs";
import { useEffect, useState } from "react";
import { FrontendFlag as Flag } from "@/app/api/__generated__/models/frontendFlag";
import { envFlagOverride as readEnvFlagOverride } from "./env-flag-override";
import { useFlagResolutionStarted } from "./flag-resolution";
import { useFlagSource } from "./flag-source";
import { usePwFlagOverrides } from "./pw-flag-overrides";

// Declared once, on the backend (`FrontendFlag` in `backend/util/feature_flag/frontend.py`),
// which is also the set `/api/feature-flags` serves.
export { Flag };

const isPwMockEnabled = process.env.NEXT_PUBLIC_PW_TEST === "true";

const defaultFlags = {
  [Flag.SHOW_ORG_SETTINGS]: false,
  [Flag.MARKETPLACE_SEARCH_TERMS]: DEFAULT_SEARCH_TERMS,
  [Flag.CHAT_MODE_OPTION]: false,
  [Flag.LOCAL_PC_EXECUTOR]: false,
  [Flag.WORKFLOW_RECORDING]: false,
  [Flag.GENERIC_TRIGGER_AGENTS]: false,
  [Flag.CHAT_WORKSPACE_FILES]: false,
  [Flag.CHAT_PINNING]: false,
  [Flag.TASK_PROGRESS_BAR]: false,
  // Off by default so a flag service outage or a missing flag hides the card
  // rather than exposing the in-progress design to everyone.
  [Flag.SETTINGS_NOTIFICATIONS]: false,
  [Flag.DREAM_PASS_ENABLED]: false,
  [Flag.DREAM_PASS_INVALIDATE_ENTITY]: false,
  [Flag.DREAM_SKILL_LEARNING_ENABLED]: false,
  [Flag.COPILOT_BOT_PLATFORMS]: {} as Record<string, boolean>,
  [Flag.COPILOT_VOICE_MODE]: false,
  [Flag.COPILOT_AUTO_MODE]: false,
  [Flag.COPILOT_STREAM_SHADOW]: 0,
  [Flag.COPILOT_STREAM_RUNTIME]: false,
  [Flag.ONBOARDING_INTERVIEW]: false,
  [Flag.ONBOARDING_INTERVIEW_VOICE]: false,
  // Empty keeps the default onboarding order (`resolveStepOrder`).
  [Flag.ONBOARDING_STEP_ORDER]: [] as string[],
} satisfies Record<Flag, unknown>;

type FlagValues = typeof defaultFlags;

export function envFlagOverride<T extends Flag>(
  flag: T,
): FlagValues[T] | undefined {
  return readEnvFlagOverride(flag) as FlagValues[T] | undefined;
}

// A Playwright journey's runtime override wins over the build-time env one.
function pwFlagOverride<T extends Flag>(
  overrides: Record<string, unknown> | null,
  flag: T,
): FlagValues[T] | undefined {
  if (!overrides || !(flag in overrides)) return undefined;
  return resolveFlagValue(flag, overrides[flag]);
}

export function useGetFlag<T extends Flag>(flag: T): FlagValues[T] {
  const { value } = useFlagSource(flag);
  const pwOverrides = usePwFlagOverrides();
  const override = pwFlagOverride(pwOverrides, flag) ?? envFlagOverride(flag);
  const served = override ?? servedFlagValue(flag, value);
  recordFlagForSentry(flag, override === undefined ? served : undefined);
  return served;
}

const FLAG_RESOLUTION_TIMEOUT_MS = 5000;

/**
 * Same as ``useGetFlag`` but also surfaces whether the flag vendor has
 * actually answered for this flag. Callers that gate a whole route on a
 * flag should branch on ``ready`` first — short-circuiting to
 * ``notFound()`` before the vendor responds 404s users that actually have
 * the flag on. Falls back to "ready" after ``FLAG_RESOLUTION_TIMEOUT_MS``
 * so an unregistered flag key doesn't spin forever; ``answered`` stays
 * false then, for callers that must not act on a timeout. The timeout only
 * counts from the moment the vendor can actually start answering: while the
 * provider is still waiting on the session it would otherwise expire first
 * and serve the default to a user whose flag is on.
 */
export function useFlagStatus<T extends Flag>(
  flag: T,
): { enabled: FlagValues[T]; ready: boolean; answered: boolean } {
  const { value, resolved } = useFlagSource(flag);
  const pwOverrides = usePwFlagOverrides();
  const override = pwFlagOverride(pwOverrides, flag) ?? envFlagOverride(flag);

  const resolutionStarted = useFlagResolutionStarted();
  const [timedOut, setTimedOut] = useState(false);
  useEffect(() => {
    if (!resolutionStarted) return;
    const timer = setTimeout(
      () => setTimedOut(true),
      FLAG_RESOLUTION_TIMEOUT_MS,
    );
    return () => clearTimeout(timer);
  }, [resolutionStarted]);

  const served = override ?? servedFlagValue(flag, value);
  recordFlagForSentry(flag, override === undefined ? served : undefined);

  // Until hydration ends a Playwright override can't be read yet, so a route
  // gate must not act on the default it would replace.
  if (isPwMockEnabled && pwOverrides === null) {
    return { enabled: served, ready: false, answered: false };
  }
  if (override !== undefined || isPwMockEnabled) {
    return { enabled: served, ready: true, answered: true };
  }
  return {
    enabled: served,
    ready: resolved || timedOut,
    answered: resolved,
  };
}

function servedFlagValue<T extends Flag>(flag: T, value: unknown) {
  if (isPwMockEnabled) return defaultFlags[flag];
  return resolveFlagValue(flag, value);
}

// PostHog answers a flag with no payload as a bare boolean, so a JSON-valued
// flag can arrive as `true` and reach a consumer that calls `.map` on it.
// `typeof` alone can't separate an array from an object; both are "object".
export function resolveFlagValue<T extends Flag>(
  flag: T,
  value: unknown,
): FlagValues[T] {
  const fallback = defaultFlags[flag];

  if (value === undefined || value === null) return fallback;

  if (Array.isArray(fallback)) {
    return (Array.isArray(value) ? value : fallback) as FlagValues[T];
  }

  if (fallback !== null && typeof fallback === "object") {
    const isPlainObject = typeof value === "object" && !Array.isArray(value);
    return (isPlainObject ? value : fallback) as FlagValues[T];
  }

  return (typeof value === typeof fallback ? value : fallback) as FlagValues[T];
}

// Records the value served, not the vendor's; env overrides pass undefined.
// Called during render, not in an effect: a component that throws in the same
// render never commits, and its error would reach Sentry without the flag.
// Sentry's flag context holds booleans only; JSON-valued flags are skipped.
// A recording failure must never break a flag read.
function recordFlagForSentry(key: string, value: unknown) {
  if (typeof value !== "boolean") return;
  try {
    Sentry.getClient()
      ?.getIntegrationByName<FeatureFlagsIntegration>("FeatureFlags")
      ?.addFeatureFlag(key, value);
  } catch (error) {
    // Debug, not warn: captureConsoleIntegration would send it to Sentry.
    console.debug(`Could not record flag ${key} for Sentry`, error);
  }
}
