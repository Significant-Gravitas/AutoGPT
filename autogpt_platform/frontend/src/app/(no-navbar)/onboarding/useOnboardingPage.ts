import { postV1CompleteOnboardingStep } from "@/app/api/__generated__/endpoints/onboarding/onboarding";
import { useWaitingTeamPlan } from "@/app/(platform)/PaywallGate/useWaitingTeamPlan";
import { INVITATION_PARAM } from "@/components/contextual/InvitationSheet/helpers";
import { useIsAnsweringInvitation } from "@/components/contextual/InvitationSheet/useIsAnsweringInvitation";
import { useShownPlan } from "@/components/contextual/StartOrganization/useShownPlan";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import * as Sentry from "@sentry/nextjs";
import { trackAdsConversion } from "@/services/analytics/google-ads";
import { trackTrialCheckoutAbandoned } from "@/services/analytics/monetization-analytics";
import { environment } from "@/services/environment";
import { useTrialCheckoutReturn } from "@/services/trials/useTrialCheckoutReturn";
import { useRouter, useSearchParams } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { pendingSetupInputs } from "./helpers";
import { stepKey } from "./progress";
import { Step, useOnboardingWizardStore } from "./store";
import { onboardingStepKey, trackOnboardingStep } from "./tracking";
import { useOnboardingLayout } from "./useOnboardingLayout";
import { useOnboardingProfile } from "./useOnboardingProfile";
import { useWizardProgress } from "./useWizardProgress";

export function useOnboardingPage() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const { isLoggedIn, isUserLoading, user } = useAuth();
  const trialConfirmation = useTrialCheckoutReturn();
  const storedStep = useOnboardingWizardStore((s) => s.currentStep);
  const goToStep = useOnboardingWizardStore((s) => s.goToStep);

  const {
    teamPlan,
    decideCoverAgain,
    steps,
    preparingStep,
    totalSteps,
    isReady,
    isPaymentEnabled,
    isSelfHostConnectEnabled,
    paidConfirmation,
  } = useOnboardingLayout({
    userID: user?.id ?? null,
    isLoggedIn,
    isUserLoading,
    trialConfirmation,
  });

  const progress = useWizardProgress({
    userID: user?.id ?? null,
    ready: isReady,
    isUserSettled: !isUserLoading,
    steps,
    hasPaywall: isPaymentEnabled,
  });
  const currentStep =
    isPaymentEnabled && !environment.isLocal()
      ? (Math.min(storedStep, steps.subscription!) as Step)
      : storedStep;
  // One set up since the wizard was laid out. It takes the place of the
  // personal checkout alone, so no step before that is cut short.
  const laterTeamPlan = useWaitingTeamPlan({
    enabled: isReady && isPaymentEnabled && currentStep === steps.subscription,
  });
  const shown = useShownPlan(teamPlan ?? laterTeamPlan);
  const profile = useOnboardingProfile({
    user,
    enabled: progress.isReady && currentStep === preparingStep,
  });
  const completion = useRef<{ userID: string | undefined } | null>(null);
  const activeUserID = useRef(user?.id);
  activeUserID.current = user?.id;
  const [completionError, setCompletionError] = useState<{
    userID: string | undefined;
    message: string;
  } | null>(null);
  const setupWaitingFor = pendingSetupInputs({
    hasAccount: !!user,
    isLayoutReady: isReady,
    isProgressReady: progress.isReady,
  });
  // Once per page: the placeholder remounts as the page moves between its
  // loading states, and one slow setup is one report.
  const reportedSlowSetup = useRef(false);

  function reportSlowSetup() {
    if (reportedSlowSetup.current) return;
    reportedSlowSetup.current = true;
    Sentry.captureMessage("Onboarding setup did not load in time", {
      level: "warning",
      tags: {
        context: "onboarding-setup",
        waiting_for: setupWaitingFor.join(","),
      },
    });
  }

  useEffect(() => {
    return () => {
      completion.current = null;
    };
  }, [user?.id]);

  // Writing the step takes everything else out of the address, an invitation
  // that is open too, so it waits for that to close. Only the team plan's page
  // opens one: elsewhere what the address still names is taken out.
  const isAnswering = useIsAnsweringInvitation() && shown.plan !== null;
  useEffect(() => {
    if (!progress.isReady || isAnswering) return;
    if (currentStep !== storedStep) goToStep(currentStep);
    if (searchParams.get("trial") === "cancelled") {
      trackTrialCheckoutAbandoned("onboarding");
    }
    const key = stepKey(steps, currentStep);
    if (
      searchParams.get("step") !== key ||
      searchParams.has(INVITATION_PARAM)
    ) {
      router.replace(`/onboarding?step=${key}`, { scroll: false });
    }
  }, [
    progress.isReady,
    isAnswering,
    currentStep,
    storedStep,
    goToStep,
    steps,
    searchParams,
    router,
  ]);

  // Every step opens at its top, where Back and Skip are, however far down
  // the one before it was left.
  useEffect(() => {
    if (window.scrollY > 0) window.scrollTo(0, 0);
  }, [currentStep]);

  const trackingKey = onboardingStepKey(steps, currentStep);
  useEffect(() => {
    if (progress.isReady && trackingKey) trackOnboardingStep(trackingKey);
  }, [progress.isReady, trackingKey]);

  // What it stood still for is settled once they have joined another one.
  function handleInvitationAnswered() {
    shown.handleCreating(null);
    decideCoverAgain();
  }

  async function handlePreparingComplete() {
    if (
      !progress.isReady ||
      completion.current?.userID === user?.id ||
      (isPaymentEnabled && !environment.isLocal())
    )
      return;
    const attempt = { userID: user?.id };
    completion.current = attempt;
    function isCurrent() {
      return (
        completion.current === attempt && activeUserID.current === user?.id
      );
    }
    setCompletionError(null);
    try {
      await useOnboardingWizardStore.getState().flushProgress?.();
      if (!isCurrent()) return;
      await profile.ensureSaved();
      if (!isCurrent()) return;
      const result = await postV1CompleteOnboardingStep({
        step: "ONBOARDING_COMPLETE",
      });
      if (!isCurrent()) return;
      if (result.status !== 200) throw new Error("Completion failed");
      trackAdsConversion("onboarding_complete", {
        transactionID: user?.id,
        email: user?.email,
      });
      progress.finish();
      router.replace("/home");
    } catch {
      if (!isCurrent()) return;
      setCompletionError({
        userID: user?.id,
        message:
          "We couldn't finish setting up your account. Your progress is saved; please retry.",
      });
    } finally {
      if (completion.current === attempt) completion.current = null;
    }
  }

  return {
    currentStep,
    isLoading: !progress.isReady || !isReady,
    progressError: progress.error,
    progressConflict: progress.conflict,
    retryProgress: progress.retry,
    teamPlan: shown.plan,
    isCreatingOrganization: shown.isCreating,
    handleCreating: shown.handleCreating,
    handleInvitationAnswered,
    completionError:
      profile.error ??
      (completionError?.userID === user?.id ? completionError?.message : null),
    handlePreparingComplete,
    isPaymentEnabled,
    isSelfHostConnectEnabled,
    // The plan's team joins once nothing is left to pay for: the trial or
    // plan is confirmed (which removes the paywall), or none is configured.
    // Local development skips Stripe, so it hires straight away.
    canHireTeam: !isPaymentEnabled || environment.isLocal(),
    steps,
    preparingStep,
    totalSteps,
    trialConfirmation,
    paidConfirmation,
    setupWaitingFor,
    reportSlowSetup,
  };
}
