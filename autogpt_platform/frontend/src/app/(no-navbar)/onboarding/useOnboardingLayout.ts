import { usePlatformPayment } from "@/hooks/usePlatformPayment";
import { environment } from "@/services/environment";
import { useFlagResolutionStarted } from "@/services/feature-flags/flag-resolution";
import { Flag, useFlagStatus } from "@/services/feature-flags/use-get-flag";
import { Experiment } from "@/app/api/__generated__/models/experiment";
import { useExperiment } from "@/services/experiments/useExperiment";
import { useEffect, useState } from "react";
import { hasInterviewArm } from "./helpers";
import { useSignInConnection } from "./steps/AccessStep/useSignInConnection";
import { useSignInProvider } from "./steps/AccessStep/useSignInProvider";
import { buildStepLayout, resolveStepOrder, type Step } from "./store";
import { useCoveringOrganization } from "./useCoveringOrganization";
import { useFrozenPerUser } from "./useFrozenPerUser";
import { usePaidCheckoutStatus } from "./usePaidCheckoutStatus";

// How long onboarding waits for the interview flag's answer, and the
// person's arm of the interview experiment once the flag is on, past the
// flag's own timeout (which serves its default, not an answer), before it
// lays the wizard out without the interview for this visit.
export const INTERVIEW_FLAG_WAIT_MS = 10_000;

export function useOnboardingLayout({
  userID,
  isLoggedIn,
  isUserLoading,
  trialConfirmation,
}: {
  userID: string | null;
  isLoggedIn: boolean;
  isUserLoading: boolean;
  trialConfirmation: { ready: boolean; active: boolean | undefined };
}) {
  const payment = usePlatformPayment();
  const stepOrder = useFlagStatus(Flag.ONBOARDING_STEP_ORDER);
  const signIn = useSignInProvider(userID);
  const connection = useSignInConnection(userID, signIn.provider);
  const interview = useFlagStatus(Flag.ONBOARDING_INTERVIEW);
  const isInterviewFlagOn = interview.answered && interview.enabled;
  // Read only once the flag is on, so nobody it leaves out is enrolled.
  const arm = useExperiment(Experiment.ONBOARDING_INTERVIEW, {
    enabled: isInterviewFlagOn,
  });
  const isInterviewAnswered =
    interview.answered &&
    (!isInterviewFlagOn || (arm.isResolved && !arm.isError));
  const hasWaitedForInterview = useHasWaited(
    INTERVIEW_FLAG_WAIT_MS,
    !isInterviewAnswered,
  );

  const flagsReady = payment.isResolved;
  // Resolved once per account: a setting or flag change must not reorder an
  // active wizard. Payment and placement resolve apart, so a checkout return
  // is confirmed without waiting on the sign-in lookup. A failed payment read
  // is laid out as off but not frozen, so a later success still counts.
  const hasPayment = useFrozenPerUser(
    userID,
    flagsReady && !payment.isError && !isUserLoading,
    () => payment.isPaymentEnabled,
  );
  const placement = useFrozenPerUser(
    userID,
    stepOrder.ready && signIn.isReady && connection.isReady && !isUserLoading,
    () => ({
      requestedOrder: stepOrder.enabled,
      // A sign-in that already connected everything needs no access step.
      hasAccess: signIn.provider !== null && !connection.isConnected,
    }),
  );
  // The interview flag's answer and the person's arm, or, once
  // INTERVIEW_FLAG_WAIT_MS has run out without both or the arm's read
  // failed, no interview for this visit.
  const interviewLayout = useFrozenPerUser(
    userID,
    (isInterviewAnswered || hasWaitedForInterview || arm.isError) &&
      !isUserLoading,
    () => ({
      hasInterview:
        isInterviewAnswered &&
        isInterviewFlagOn &&
        hasInterviewArm(arm.variant),
      isAnswered: isInterviewAnswered,
    }),
  );
  // The paywall moves the access step, so the order follows payment as the
  // layout sees it: off until a read succeeds.
  const order = placement
    ? resolveStepOrder(placement.requestedOrder, { paywall: !!hasPayment })
    : undefined;
  const paidConfirmation = usePaidCheckoutStatus(
    userID,
    !!hasPayment && !environment.isLocal(),
  );
  const covering = useCoveringOrganization(userID, hasPayment);
  // A plan that applies in the open organization: their own, or the plan of
  // the organization that covers them, once it is the one open. Their own
  // tier is unchanged, and their personal organization still asks for one.
  const userHasActivePlan =
    trialConfirmation.active ||
    paidConfirmation.active ||
    covering.coversOpenOrg;
  const isPaymentEnabled = !!hasPayment && !userHasActivePlan;
  // A checkout return holds the wizard only while it needs a payment.
  const waitsForPayment = covering.isReady && !covering.coversOpenOrg;
  const isSelfHostConnectEnabled = !isPaymentEnabled && environment.isLocal();
  const steps = buildStepLayout({
    hasPaywall: isPaymentEnabled,
    // With no paywall configured the plan stands alone. A plan that is
    // already paid for was seen on the way to Stripe, so it is not repeated.
    hasPlan: !hasPayment,
    hasConnect: isSelfHostConnectEnabled,
    // Tool connection runs strictly after paywall confirmation (or after the
    // standalone plan when no paywall is configured).
    hasConnectTools: !isPaymentEnabled,
    hasAccess: !!placement?.hasAccess,
    hasInterview: !!interviewLayout?.hasInterview,
    order,
  });
  return {
    teamPlanWaiting: covering.teamPlanWaiting,
    teamPlanOrganizationName: covering.teamPlanOrganizationName,
    teamPlanAbout: covering.teamPlanAbout,
    steps,
    preparingStep: steps.preparing as Step,
    totalSteps: steps.preparing - 1,
    isReady:
      flagsReady &&
      !!placement &&
      !!interviewLayout &&
      !isUserLoading &&
      (!isLoggedIn || !paidConfirmation.isLoading) &&
      trialConfirmation.ready &&
      covering.isReady &&
      (paidConfirmation.ready || !waitsForPayment),
    paidConfirmation: {
      ...paidConfirmation,
      pending: waitsForPayment && paidConfirmation.pending,
      error: waitsForPayment ? paidConfirmation.error : null,
    },
    isPaymentEnabled,
    isSelfHostConnectEnabled,
    // The layout holds the interview flag's answer and the person's arm, not
    // a wait that ran out or a read that failed.
    isLayoutAnswered: !!interviewLayout?.isAnswered,
  };
}

// Whether *ms* have passed, while *isWaiting*, since the flag service could
// start answering.
function useHasWaited(ms: number, isWaiting: boolean) {
  const isResolutionStarted = useFlagResolutionStarted();
  const [hasWaited, setHasWaited] = useState(false);
  useEffect(() => {
    if (!isResolutionStarted || !isWaiting) return;
    const timer = setTimeout(() => setHasWaited(true), ms);
    return () => clearTimeout(timer);
  }, [isResolutionStarted, isWaiting, ms]);
  return hasWaited;
}
