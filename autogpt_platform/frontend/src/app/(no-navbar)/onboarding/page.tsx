"use client";
import { Button } from "@/components/atoms/Button/Button";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { cn } from "@/lib/utils";
import { ArrowLeft01Icon, Logout03Icon } from "@hugeicons/core-free-icons";
import { LoadingSetup } from "./components/LoadingSetup/LoadingSetup";
import { ProgressBar } from "./components/ProgressBar";
import { ProgressError } from "./components/ProgressError";
import { StepIndicator } from "./components/StepIndicator";
import { TeamPlanStart } from "./components/TeamPlanStart";
import { WizardPlaceholder } from "./components/WizardPlaceholder";
import { orderedSteps } from "./progress";
import { AccessStep } from "./steps/AccessStep/AccessStep";
import { BrainDumpStep } from "./steps/BrainDumpStep/BrainDumpStep";
import { ConnectStep } from "./steps/ConnectStep/ConnectStep";
import { ConnectToolsStep } from "./steps/ConnectToolsStep/ConnectToolsStep";
import { InterviewStep } from "./steps/InterviewStep/InterviewStep";
import { IntroStep } from "./steps/IntroStep/IntroStep";
import { PreparingStep } from "./steps/PreparingStep";
import { RoleStep } from "./steps/RoleStep";
import { PlanTrialStep } from "./steps/SubscriptionStep/PlanTrialStep";
import { useOnboardingWizardStore } from "./store";
import { useOnboardingPage } from "./useOnboardingPage";

export default function OnboardingPage() {
  const {
    teamPlan,
    isCreatingOrganization,
    handleCreating,
    handleInvitationAnswered,
    currentStep,
    isLoading,
    handlePreparingComplete,
    isPaymentEnabled,
    isSelfHostConnectEnabled,
    canHireTeam,
    steps,
    preparingStep,
    totalSteps,
    trialConfirmation,
    paidConfirmation,
    progressError,
    progressConflict,
    retryProgress,
    completionError,
    setupWaitingFor,
    reportSlowSetup,
  } = useOnboardingPage();
  const prevStep = useOnboardingWizardStore((s) => s.prevStep);
  const isStepBusy = useOnboardingWizardStore((s) => s.isStepBusy);
  const stepBack = useOnboardingWizardStore((s) => s.stepBack);

  if (teamPlan) {
    return (
      <TeamPlanStart
        plan={teamPlan}
        isCreating={isCreatingOrganization}
        onCreating={handleCreating}
        onAnswered={handleInvitationAnswered}
      />
    );
  }
  if (isLoading && paidConfirmation.error)
    return (
      <ErrorCard
        context="your payment"
        responseError={{ message: paidConfirmation.error }}
        onRetry={paidConfirmation.retry}
      />
    );
  if (isLoading && paidConfirmation.pending)
    return (
      <WizardPlaceholder
        message="Confirming your subscription…"
        totalSteps={totalSteps}
        showMessage
      />
    );
  if (isLoading)
    return !trialConfirmation.ready ? (
      <WizardPlaceholder
        message="Confirming your trial and card setup…"
        totalSteps={totalSteps}
        showMessage
      />
    ) : progressError ? (
      <ProgressError
        message={progressError}
        conflict={progressConflict}
        retry={retryProgress}
      />
    ) : (
      <LoadingSetup
        totalSteps={totalSteps}
        waitingFor={setupWaitingFor}
        onSlow={reportSlowSetup}
      />
    );

  // ProgressBar + StepIndicator track only the user-interactive steps.
  // PreparingStep is a transition view that hides both indicators.
  const showDots = currentStep <= totalSteps;
  // Back is hidden on the first content step
  // and while the current step is mid-flight (brain dump processing) — there
  // is nothing coherent to go back to. Read from the layout so it tracks
  // buildStepLayout rather than a hardcoded position.
  const firstContentStep = steps[orderedSteps(steps)[0]]!;
  const showBack =
    currentStep > firstContentStep &&
    currentStep <= totalSteps &&
    currentStep !== steps.connectTools &&
    !isStepBusy;
  const showProgressBar = currentStep <= totalSteps;
  const showLogout = currentStep <= totalSteps;

  return (
    <div className="flex min-h-svh w-full flex-col items-center">
      {progressError && (
        <ProgressError
          message={progressError}
          conflict={progressConflict}
          retry={retryProgress}
        />
      )}
      {completionError && (
        <ErrorCard
          context="your account setup"
          responseError={{ message: completionError }}
          onRetry={handlePreparingComplete}
        />
      )}
      {trialConfirmation.error ? (
        <ErrorCard
          context="your trial"
          responseError={{ message: trialConfirmation.error }}
          onRetry={trialConfirmation.retry}
        />
      ) : null}
      {showProgressBar && (
        <ProgressBar currentStep={currentStep} totalSteps={totalSteps} />
      )}

      {showBack && (
        <Button
          type="button"
          variant="toggle"
          size="xs"
          shape="sharp"
          onClick={() => (stepBack ?? prevStep)()}
          leadingIcon={ArrowLeft01Icon}
          className="absolute top-6 left-6"
        >
          Back
        </Button>
      )}

      <div
        className={cn(
          "flex w-full min-w-0 flex-1 items-center justify-center",
          currentStep === steps.subscription
            ? "pt-3 pb-8 lg:pb-2"
            : "pt-16 pb-8",
          // The first step has no Back or Skip to leave room for.
          currentStep === steps.team && "max-md:pt-8",
        )}
      >
        {currentStep === steps.access && <AccessStep />}
        {currentStep === steps.team && <IntroStep slide="team" />}
        {currentStep === steps.autopilot && <IntroStep slide="autopilot" />}
        {currentStep === steps.role && <RoleStep />}
        {currentStep === steps.painPoints && <BrainDumpStep />}
        {currentStep === steps.interview && <InterviewStep />}
        {isSelfHostConnectEnabled && currentStep === steps.connect && (
          <ConnectStep />
        )}
        {currentStep === steps.subscription && (
          <PlanTrialStep hasPaywall={isPaymentEnabled} />
        )}
        {!isPaymentEnabled && currentStep === steps.connectTools && (
          <ConnectToolsStep />
        )}
        {currentStep === preparingStep && (
          <PreparingStep
            onComplete={handlePreparingComplete}
            canHire={canHireTeam}
          />
        )}
      </div>

      {showDots && (
        <div
          className={
            currentStep === steps.subscription ? "pb-8 lg:pb-4" : "pb-8"
          }
        >
          <StepIndicator totalSteps={totalSteps} currentStep={currentStep} />
        </div>
      )}

      {showLogout && (
        <Button
          as="NextLink"
          href="/logout"
          variant="toggle"
          size="xs"
          shape="sharp"
          leadingIcon={Logout03Icon}
          className="absolute bottom-6 left-6"
        >
          Log out
        </Button>
      )}
    </div>
  );
}
