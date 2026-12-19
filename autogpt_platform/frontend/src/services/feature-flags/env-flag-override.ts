import { FrontendFlag as Flag } from "@/app/api/__generated__/models/frontendFlag";

// Plain module (no "use client"), so the server can apply the same build-time
// override as the browser before it reads anything a flag gates.

/**
 * Read a per-flag override from the build-time env.
 *
 * Set ``NEXT_PUBLIC_FORCE_FLAG_<NAME>=true|false`` (``NAME`` = flag value
 * with ``-`` → ``_``, upper-cased) to bypass the flag service for that flag
 * in local dev.  Returns ``undefined`` when no override is configured so
 * the caller falls through to the flag service / ``defaultFlags``.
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
    case Flag.SHOW_ORG_SETTINGS:
      return process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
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

export function envFlagOverride(flag: Flag): boolean | undefined {
  if (ARRAY_TYPED_FLAGS.has(flag)) return undefined;
  const raw = readEnvOverride(flag);
  if (raw === undefined) {
    return isForceAllFlags ? true : undefined;
  }
  const normalized = raw.trim().toLowerCase();
  if (["1", "true", "yes", "on"].includes(normalized)) {
    return true;
  }
  if (["0", "false", "no", "off"].includes(normalized)) {
    return false;
  }
  return isForceAllFlags ? true : undefined;
}
