"use client";

import { DEFAULT_SEARCH_TERMS } from "@/app/(platform)/marketplace/components/HeroSection/helpers";
import * as Sentry from "@sentry/nextjs";
import type { FeatureFlagsIntegration } from "@sentry/nextjs";
import { useEffect, useState } from "react";
import { FrontendFlag as Flag } from "@/app/api/__generated__/models/frontendFlag";
import { useFlagResolutionStarted } from "./flag-resolution";
import { useFlagSource } from "./flag-source";
import { usePwFlagOverrides } from "./pw-flag-overrides";

// Declared once, on the backend (`FrontendFlag` in `backend/util/feature_flag/frontend.py`),
// which is also the set `/api/feature-flags` serves.
export { Flag };

const isPwMockEnabled = process.env.NEXT_PUBLIC_PW_TEST === "true";

const defaultFlags = {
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
  [Flag.SHOW_ORG_SETTINGS]: false,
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
  // Tasks and the new Home: off keeps chat and Home exactly as before.
  [Flag.EXPERT_TASKS]: false,
} satisfies Record<Flag, unknown>;

type FlagValues = typeof defaultFlags;

/**
 * Read a per-flag override from the build-time env.
 *
 * Set ``NEXT_PUBLIC_FORCE_FLAG_<NAME>=true|false`` (``NAME`` = flag value
 * with ``-`` → ``_``, upper-cased) to bypass the flag service for that flag
 * in local dev.  Returns ``undefined`` when no override is configured so
 * the caller falls through to the flag service / ``defaultFlags``.
 *
 * That transform is a naming *convention*, not code: the mapping below is
 * an explicit switch, so the env var name is whatever each ``case`` spells
 * out. For every flag it happens to equal the enum member name — including
 * ``SHOW_ORG_SETTINGS``, whose value is already upper-snake and so
 * transforms to itself.
 *
 * Note: ``NEXT_PUBLIC_*`` env vars are baked into the bundle at build
 * time, so the frontend image must be rebuilt after changing them.
 *
 * Each flag is mapped via a literal ``process.env.NEXT_PUBLIC_FORCE_FLAG_X``
 * lookup so Next.js / Turbopack can statically inline the value into the
 * client bundle. A dynamic ``process.env[envName]`` lookup compiles to a
 * runtime read of the browser-side polyfilled ``process.env`` object,
 * which is always empty — so the override silently no-ops in dev.
 */
function readEnvOverride(flag: Flag): string | undefined {
  switch (flag) {
    case Flag.MARKETPLACE_SEARCH_TERMS:
      return process.env.NEXT_PUBLIC_FORCE_FLAG_MARKETPLACE_SEARCH_TERMS;
    case Flag.CHAT_MODE_OPTION:
      return process.env.NEXT_PUBLIC_FORCE_FLAG_CHAT_MODE_OPTION;
    case Flag.LOCAL_PC_EXECUTOR:
      return process.env.NEXT_PUBLIC_FORCE_FLAG_LOCAL_PC_EXECUTOR;
    case Flag.WORKFLOW_RECORDING:
      return process.env.NEXT_PUBLIC_FORCE_FLAG_WORKFLOW_RECORDING;
    case Flag.GENERIC_TRIGGER_AGENTS:
      return process.env.NEXT_PUBLIC_FORCE_FLAG_GENERIC_TRIGGER_AGENTS;
    case Flag.CHAT_WORKSPACE_FILES:
      return process.env.NEXT_PUBLIC_FORCE_FLAG_CHAT_WORKSPACE_FILES;
    case Flag.CHAT_PINNING:
      return process.env.NEXT_PUBLIC_FORCE_FLAG_CHAT_PINNING;
    case Flag.TASK_PROGRESS_BAR:
      return process.env.NEXT_PUBLIC_FORCE_FLAG_TASK_PROGRESS_BAR;
    case Flag.SETTINGS_NOTIFICATIONS:
      return process.env.NEXT_PUBLIC_FORCE_FLAG_SETTINGS_NOTIFICATIONS;
    case Flag.DREAM_PASS_ENABLED:
      return process.env.NEXT_PUBLIC_FORCE_FLAG_DREAM_PASS_ENABLED;
    case Flag.DREAM_PASS_INVALIDATE_ENTITY:
      return process.env.NEXT_PUBLIC_FORCE_FLAG_DREAM_PASS_INVALIDATE_ENTITY;
    case Flag.SHOW_ORG_SETTINGS:
      // Development and tests only: it shows the organization screens, but
      // the backend's gate still answers their requests (FORCE_FLAG_SHOW_ORG_SETTINGS
      // there), so a deployment sets only the backend's variable.
      return process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
    case Flag.DREAM_SKILL_LEARNING_ENABLED:
      return process.env.NEXT_PUBLIC_FORCE_FLAG_DREAM_SKILL_LEARNING_ENABLED;
    case Flag.COPILOT_VOICE_MODE:
      return process.env.NEXT_PUBLIC_FORCE_FLAG_COPILOT_VOICE_MODE;
    case Flag.COPILOT_AUTO_MODE:
      return process.env.NEXT_PUBLIC_FORCE_FLAG_COPILOT_AUTO_MODE;
    case Flag.COPILOT_STREAM_RUNTIME:
      return process.env.NEXT_PUBLIC_FORCE_FLAG_COPILOT_STREAM_RUNTIME;
    case Flag.ONBOARDING_INTERVIEW:
      return process.env.NEXT_PUBLIC_FORCE_FLAG_ONBOARDING_INTERVIEW;
    case Flag.ONBOARDING_INTERVIEW_VOICE:
      return process.env.NEXT_PUBLIC_FORCE_FLAG_ONBOARDING_INTERVIEW_VOICE;
    case Flag.EXPERT_TASKS:
      return process.env.NEXT_PUBLIC_FORCE_FLAG_EXPERT_TASKS;
    case Flag.COPILOT_BOT_PLATFORMS:
    case Flag.COPILOT_STREAM_SHADOW:
    case Flag.ONBOARDING_STEP_ORDER:
      return undefined;
  }
}

// Array-typed flags (e.g. ``MARKETPLACE_SEARCH_TERMS``)
// cannot be meaningfully overridden through a single boolean string env
// var — returning ``true`` / ``false`` would clash with the array type
// callers expect.  These flags are still subject to the flag service + the
// ``defaultFlags`` fallback; the env override path just skips them.
const ARRAY_TYPED_FLAGS: ReadonlySet<Flag> = new Set([
  Flag.MARKETPLACE_SEARCH_TERMS,
  Flag.COPILOT_BOT_PLATFORMS,
  Flag.COPILOT_STREAM_SHADOW,
  Flag.ONBOARDING_STEP_ORDER,
]);

// Master local-dev switch: ``NEXT_PUBLIC_FORCE_ALL_FLAGS=true`` turns every
// boolean flag on without listing them individually. A per-flag
// ``NEXT_PUBLIC_FORCE_FLAG_<NAME>`` still wins, so one flag can be excluded
// with ``=false`` while the rest stay forced. Array/JSON-typed flags keep
// their served / default values.
//
// Inert in a production build, mirroring the backend's app_env guard:
// NEXT_PUBLIC_* vars are inlined at build time, so one stray value in a
// production env file would otherwise bake every fail-closed gate open into
// the client bundle. Per-flag overrides are unaffected.
const isForceAllFlags =
  process.env.NODE_ENV !== "production" &&
  ["1", "true", "yes", "on"].includes(
    (process.env.NEXT_PUBLIC_FORCE_ALL_FLAGS ?? "").trim().toLowerCase(),
  );

export function envFlagOverride<T extends Flag>(
  flag: T,
): FlagValues[T] | undefined {
  if (ARRAY_TYPED_FLAGS.has(flag)) return undefined;
  const raw = readEnvOverride(flag);
  if (raw === undefined) {
    return isForceAllFlags ? (true as FlagValues[T]) : undefined;
  }
  const normalized = raw.trim().toLowerCase();
  if (["1", "true", "yes", "on"].includes(normalized)) {
    return true as FlagValues[T];
  }
  if (["0", "false", "no", "off"].includes(normalized)) {
    return false as FlagValues[T];
  }
  return isForceAllFlags ? (true as FlagValues[T]) : undefined;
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
