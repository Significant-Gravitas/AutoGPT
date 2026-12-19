import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { FrontendFlag } from "@/app/api/__generated__/models/frontendFlag";

const reads = vi.hoisted(() => ({
  flags: vi.fn(),
  platformConfig: vi.fn(),
  assignment: vi.fn(),
  credentials: vi.fn(),
  subscription: vi.fn(),
  onboarding: vi.fn(),
  providers: vi.fn(),
}));

vi.mock("next/headers", () => ({
  headers: async () => new Headers({ cookie: "session=1" }),
}));
vi.mock(
  "@/app/api/__generated__/endpoints/feature-flags/feature-flags",
  () => ({
    getFeatureFlags: reads.flags,
  }),
);
vi.mock(
  "@/app/api/__generated__/endpoints/platform-config/platform-config",
  () => ({
    getPlatformConfig: reads.platformConfig,
  }),
);
vi.mock("@/app/api/__generated__/endpoints/experiments/experiments", () => ({
  getExperimentsGetExperimentAssignment: reads.assignment,
}));
vi.mock("@/app/api/__generated__/endpoints/integrations/integrations", () => ({
  getV1ListCredentialsByProvider: reads.credentials,
}));
vi.mock("@/app/api/__generated__/endpoints/credits/credits", () => ({
  getSubscriptionStatus: reads.subscription,
}));
vi.mock("@/app/api/__generated__/endpoints/onboarding/onboarding", () => ({
  getV1OnboardingState: reads.onboarding,
}));
vi.mock("@/lib/auth/server/listSignInProviders", () => ({
  listSignInProviders: reads.providers,
}));

import {
  ONBOARDING_PREFILL_DEADLINE_MS,
  readOnboardingPrefill,
} from "../readOnboardingPrefill";

const STATE = {
  userId: "user-1",
  completedSteps: [],
  wizardProgress: null,
  wizardRevision: 0,
};

function ok<T>(data: T) {
  return Promise.resolve({ status: 200, data, headers: new Headers() });
}

function flagsWith(interview: unknown) {
  return {
    configured: true,
    flags: { [FrontendFlag.ONBOARDING_INTERVIEW]: interview },
  };
}

describe("readOnboardingPrefill", () => {
  beforeEach(() => {
    reads.flags.mockImplementation(() => ok(flagsWith(false)));
    reads.platformConfig.mockImplementation(() =>
      ok({ payment_enabled: true }),
    );
    reads.assignment.mockImplementation(() =>
      ok({ experiment_key: "onboarding-interview-experiment", variant: "x" }),
    );
    reads.credentials.mockImplementation(() => ok([]));
    reads.subscription.mockImplementation(() => ok({ tier: "NO_TIER" }));
    reads.onboarding.mockImplementation(() => ok(STATE));
    reads.providers.mockResolvedValue(["credential"]);
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllEnvs();
    vi.clearAllMocks();
  });

  test("reads what the wizard waits on, for the account in the session", async () => {
    const prefill = await readOnboardingPrefill("user-1");

    expect(prefill).toMatchObject({
      userID: "user-1",
      platformConfig: { payment_enabled: true },
      featureFlags: flagsWith(false),
      signInProviders: ["credential"],
      subscription: { tier: "NO_TIER" },
      onboardingState: STATE,
    });
    expect(prefill.interviewAssignment).toBeUndefined();
    expect(prefill.signInConnection).toBeUndefined();
    // The browser asks for the arm only while the flag is on, and asking enrols.
    expect(reads.assignment).not.toHaveBeenCalled();
    expect(reads.credentials).not.toHaveBeenCalled();
    expect(reads.providers).toHaveBeenCalledWith(expect.any(Headers));
  });

  test("with the interview flag on, it reads the person's arm", async () => {
    reads.flags.mockImplementation(() => ok(flagsWith(true)));

    const prefill = await readOnboardingPrefill("user-1");

    expect(reads.assignment).toHaveBeenCalledWith(
      "onboarding-interview-experiment",
    );
    expect(prefill.interviewAssignment).toEqual({
      assignment: {
        experiment_key: "onboarding-interview-experiment",
        variant: "x",
      },
    });
  });

  test("a build-time override decides the arm read, as in the browser", async () => {
    reads.flags.mockImplementation(() => ok(flagsWith(true)));
    vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_ONBOARDING_INTERVIEW", "false");

    await readOnboardingPrefill("user-1");
    expect(reads.assignment).not.toHaveBeenCalled();

    reads.flags.mockImplementation(() => ok(flagsWith(false)));
    vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_ONBOARDING_INTERVIEW", "true");

    await readOnboardingPrefill("user-1");
    expect(reads.assignment).toHaveBeenCalledTimes(1);
  });

  test("a Playwright run leaves the arm to the browser", async () => {
    reads.flags.mockImplementation(() => ok(flagsWith(true)));
    vi.stubEnv("NEXT_PUBLIC_PW_TEST", "true");

    await readOnboardingPrefill("user-1");

    expect(reads.assignment).not.toHaveBeenCalled();
  });

  test("a sign-in with an access step has its saved connections read", async () => {
    reads.providers.mockResolvedValue(["credential", "google"]);

    const prefill = await readOnboardingPrefill("user-1");

    expect(reads.credentials).toHaveBeenCalledWith("google");
    expect(prefill.signInConnection).toEqual({
      provider: "google",
      credentials: [],
    });
  });

  test("a read that fails or answers other than 200 is left for the browser", async () => {
    reads.subscription.mockRejectedValue(new Error("down"));
    reads.onboarding.mockImplementation(() =>
      Promise.resolve({ status: 422, data: {}, headers: new Headers() }),
    );
    reads.providers.mockRejectedValue(new Error("no session"));

    const prefill = await readOnboardingPrefill("user-1");

    expect(prefill.subscription).toBeUndefined();
    expect(prefill.onboardingState).toBeUndefined();
    expect(prefill.signInProviders).toBeUndefined();
    expect(prefill.platformConfig).toEqual({ payment_enabled: true });
  });

  test("a read that hasn't answered by the deadline is left out, and the rest kept", async () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    reads.subscription.mockReturnValue(new Promise(() => {}));

    const read = readOnboardingPrefill("user-1");
    await vi.advanceTimersByTimeAsync(ONBOARDING_PREFILL_DEADLINE_MS);
    const prefill = await read;

    expect(prefill.subscription).toBeUndefined();
    expect(prefill.onboardingState).toEqual(STATE);
    expect(warn).toHaveBeenCalledWith(expect.stringContaining("subscription"));
  });

  test("reads that answer in time log no missed deadline", async () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});

    await readOnboardingPrefill("user-1");
    await vi.advanceTimersByTimeAsync(ONBOARDING_PREFILL_DEADLINE_MS);

    expect(warn).not.toHaveBeenCalled();
  });
});
