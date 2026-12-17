import { getSubscriptionStatus } from "@/app/api/__generated__/endpoints/credits/credits";
import { getExperimentsGetExperimentAssignment } from "@/app/api/__generated__/endpoints/experiments/experiments";
import { getFeatureFlags } from "@/app/api/__generated__/endpoints/feature-flags/feature-flags";
import { getV1ListCredentialsByProvider } from "@/app/api/__generated__/endpoints/integrations/integrations";
import { getV1OnboardingState } from "@/app/api/__generated__/endpoints/onboarding/onboarding";
import { getPlatformConfig } from "@/app/api/__generated__/endpoints/platform-config/platform-config";
import { Experiment } from "@/app/api/__generated__/models/experiment";
import type { FrontendFlagValues } from "@/app/api/__generated__/models/frontendFlagValues";
import { FrontendFlag } from "@/app/api/__generated__/models/frontendFlag";
import { listSignInProviders } from "@/lib/auth/server/listSignInProviders";
import { envFlagOverride } from "@/services/feature-flags/env-flag-override";
import { headers } from "next/headers";
import type { OnboardingPrefill } from "../prefill";
import { findAccessProvider } from "../steps/AccessStep/accessProviderIDs";

// The page waits for these reads before it streams the wizard, so a slow
// backend can hold it this long at most; whatever hasn't answered by then the
// browser asks for itself, as it did before the server read anything.
export const ONBOARDING_PREFILL_DEADLINE_MS = 1_500;

/**
 * Everything the wizard waits on before its first step, read on the server
 * while the browser is still loading the page's code. Never rejects: a read
 * that fails is left out.
 */
export async function readOnboardingPrefill(
  userID: string,
): Promise<OnboardingPrefill> {
  const readAt = Date.now();
  const deadline = startDeadline(ONBOARDING_PREFILL_DEADLINE_MS);
  try {
    const requestHeaders = new Headers(await headers());
    const featureFlags = okData(getFeatureFlags());
    const signInProviders = listSignInProviders(requestHeaders).catch(
      () => undefined,
    );
    const [
      platformConfig,
      flags,
      interviewAssignment,
      providers,
      signInConnection,
      subscription,
      onboardingState,
    ] = await Promise.all([
      deadline.race("platform config", okData(getPlatformConfig())),
      deadline.race("feature flags", featureFlags),
      deadline.race(
        "interview assignment",
        featureFlags.then(readInterviewAssignment),
      ),
      deadline.race("sign-in providers", signInProviders),
      deadline.race(
        "sign-in connection",
        signInProviders.then(readSignInConnection),
      ),
      deadline.race("subscription", okData(getSubscriptionStatus())),
      deadline.race("onboarding state", okData(getV1OnboardingState())),
    ]);
    return {
      userID,
      readAt,
      platformConfig,
      featureFlags: flags,
      interviewAssignment,
      signInProviders: providers,
      signInConnection,
      subscription,
      onboardingState,
    };
  } catch (error) {
    console.warn("Onboarding's first-render reads failed", error);
    return { userID, readAt };
  } finally {
    deadline.report();
  }
}

// The browser asks for the arm only while the interview flag is on, and the
// read enrols the person, so the server asks in exactly the same case.
async function readInterviewAssignment(flags: FrontendFlagValues | undefined) {
  if (!isInterviewFlagOn(flags)) return undefined;
  const response = await okData(
    getExperimentsGetExperimentAssignment(Experiment.ONBOARDING_INTERVIEW),
  );
  return response === undefined ? undefined : { assignment: response };
}

// As `useFlagStatus` reads it: a Playwright run decides flags in the browser,
// a build-time override wins, and otherwise only an answered `true` is on.
function isInterviewFlagOn(flags: FrontendFlagValues | undefined) {
  if (process.env.NEXT_PUBLIC_PW_TEST === "true") return false;
  const override = envFlagOverride(FrontendFlag.ONBOARDING_INTERVIEW);
  if (override !== undefined) return override;
  return flags?.flags[FrontendFlag.ONBOARDING_INTERVIEW] === true;
}

async function readSignInConnection(providers: string[] | undefined) {
  const provider = providers ? findAccessProvider(providers) : null;
  if (!provider) return undefined;
  const credentials = await okData(getV1ListCredentialsByProvider(provider));
  return credentials === undefined ? undefined : { provider, credentials };
}

async function okData<R extends { status: number; data: unknown }>(
  request: Promise<R>,
): Promise<Extract<R, { status: 200 }>["data"] | undefined> {
  try {
    const response = await request;
    return response.status === 200
      ? (response.data as Extract<R, { status: 200 }>["data"])
      : undefined;
  } catch {
    return undefined;
  }
}

function startDeadline(ms: number) {
  const missed: string[] = [];
  let timer: ReturnType<typeof setTimeout> | undefined;
  const expired = new Promise<"expired">((resolve) => {
    timer = setTimeout(() => resolve("expired"), ms);
  });
  return {
    async race<T>(name: string, read: Promise<T>): Promise<T | undefined> {
      const result = await Promise.race([read, expired]);
      if (result !== "expired") return result as T;
      missed.push(name);
      return undefined;
    },
    report() {
      clearTimeout(timer);
      if (missed.length)
        console.warn(
          `Onboarding's first-render reads missed the deadline (${missed.join(", ")}); the browser reads them instead`,
        );
    },
  };
}
