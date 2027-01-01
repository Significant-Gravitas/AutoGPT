"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { cn } from "@/lib/utils";
import { useOpenInvitation } from "@/components/contextual/InvitationSheet/useIsAnsweringInvitation";
import { TeamPlanForm } from "@/components/contextual/StartOrganization/components/TeamPlanForm";
import type { OrganizationDraft } from "@/components/contextual/StartOrganization/helpers";
import { useShownPlan } from "@/components/contextual/StartOrganization/useShownPlan";
import { DeleteAccountFlow } from "@/components/organisms/DeleteAccountFlow/DeleteAccountFlow";
import { useCanDeleteAccount } from "@/components/organisms/DeleteAccountFlow/useCanDeleteAccount";
import { useDeleteAccountFlowOpener } from "@/components/organisms/DeleteAccountFlow/useDeleteAccountFlowOpener";
import { SubscriptionPlans } from "@/components/organisms/SubscriptionPlans/SubscriptionPlans";
import { TrialCardContent } from "@/components/organisms/TrialCard/TrialCard";
import { PaymentRecoveryCard } from "@/components/organisms/UsageExperience/PaymentRecoveryCard";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { HOME_PATH } from "@/services/org-team/useOrganizationNavigation";
import { usePaymentRecovery } from "@/services/usageExperience/usePaymentRecovery";
import { usePathname } from "next/navigation";
import { useState } from "react";
import { SwitchTierDialog } from "../settings/billing/components/SubscriptionTab/YourPlanCard/SwitchTierDialog";
import { CoveringOrgNotice } from "./components/CoveringOrgNotice/CoveringOrgNotice";
import { PausedSchedulesNotice } from "./components/PausedSchedulesNotice";
import { PaywallAccountActions } from "./components/PaywallAccountActions";
import { PaywallInvitations } from "./components/PaywallInvitations";
import { PaywallTeamPlanTitle } from "./components/PaywallTeamPlanTitle";
import { PaywallPlanChoices } from "./components/PaywallPlanChoices";
import { PaywallHeader } from "./components/PaywallHeader";
import { usePaywallModal } from "./usePaywallModal";
import { useWaitingTeamPlan } from "./useWaitingTeamPlan";

function getMaxWidth(hasTrialOffer: boolean, hasTeamPlan: boolean) {
  if (hasTeamPlan) return "576px";
  return hasTrialOffer ? "1120px" : "700px";
}

// An invitation is answered over Home. Joining may end the need for a plan;
// when the sheet closes without that, the paywall is back.
export function PaywallModal() {
  const { isOpen, isLoading } = useOpenInvitation();
  const pathname = usePathname();
  // What they typed is still there when the paywall is back.
  const [draft, setDraft] = useState<OrganizationDraft | null>(null);
  if (isOpen && pathname === HOME_PATH) return null;
  return (
    <Paywall
      draft={draft}
      onDraft={setDraft}
      mayGiveWay={isLoading && pathname === HOME_PATH}
    />
  );
}

interface PaywallProps {
  draft: OrganizationDraft | null;
  onDraft: (draft: OrganizationDraft) => void;
  /** The address names an invitation, and it isn't known yet whether that
   * waits. Nothing is created or bought that it would interrupt. */
  mayGiveWay: boolean;
}

function Paywall({ draft, onDraft, mayGiveWay }: PaywallProps) {
  const {
    isLoading,
    plans,
    retryLoadPlans,
    isRetryingPlans,
    country,
    selectedCycle,
    setSelectedCycle,
    handleSelectPlan,
    isPending,
    selectedTier,
    pendingTier,
    pendingTierLabel,
    confirmPendingTier,
    cancelPendingTier,
    handleLogout,
    handleClose: openBilling,
    trial,
    trialOffer,
    pausedWorkflowSchedules,
  } = usePaywallModal();
  // The gate only opens this modal for accounts without a plan.
  const recovery = usePaymentRecovery("NO_TIER");
  const { user } = useAuth();
  const waitingTeamPlan = useWaitingTeamPlan();
  const {
    plan: teamPlan,
    isCreating,
    handleCreating,
  } = useShownPlan(recovery.paymentFailed ? null : waitingTeamPlan);
  const canDeleteAccount = useCanDeleteAccount();
  const deletion = useDeleteAccountFlowOpener("paywall");
  // At the foot while a plan waits, above the prices otherwise.
  const accountActions = (
    <PaywallAccountActions
      onLogOut={handleLogout}
      onDelete={canDeleteAccount ? deletion.openFlow : undefined}
    />
  );

  const trialHere = { ...trial, isBlocked: trial.isBlocked || mayGiveWay };

  // Nobody buys a plan of their own while the team plan may be starting.
  function handleClose() {
    if (!isCreating) openBilling();
  }

  return (
    <Dialog
      variant="compact"
      isDismissible={!isCreating}
      title={
        teamPlan ? (
          <PaywallTeamPlanTitle email={user?.email} />
        ) : recovery.paymentFailed ? (
          "Your plan"
        ) : (
          "Choose your plan"
        )
      }
      styling={{
        maxWidth: getMaxWidth(
          !!trialOffer && !recovery.paymentFailed,
          !!teamPlan,
        ),
      }}
      controlled={{
        isOpen: true,
        set: (open) => {
          if (!open) handleClose();
        },
      }}
    >
      <Dialog.Content>
        <div
          className={cn(
            "relative flex w-full flex-col items-center gap-4 px-2",
            !teamPlan && "py-2",
          )}
        >
          {teamPlan ? null : (
            <div className="flex w-full flex-wrap justify-start gap-1">
              {accountActions}
            </div>
          )}
          {recovery.paymentFailed && !teamPlan ? (
            <>
              <PaymentRecoveryCard
                payment={recovery.payment}
                fallback="Update your payment method in billing to continue. Your chats, workflows and results are saved."
              />
              <PausedSchedulesNotice count={pausedWorkflowSchedules} />
            </>
          ) : teamPlan ? (
            <>
              {user?.email ? (
                <span className="sr-only">
                  Set up by AutoGPT for {user.email}
                </span>
              ) : null}
              <PaywallInvitations
                hasTeamPlan
                isDisabled={isCreating || isPending}
              />
              <PausedSchedulesNotice count={pausedWorkflowSchedules} />
              <TeamPlanForm
                plan={teamPlan}
                draft={draft}
                onDraft={onDraft}
                onCreating={handleCreating}
                isDisabled={mayGiveWay}
              />
            </>
          ) : (
            <>
              <PaywallHeader />
              <CoveringOrgNotice />
              <PaywallInvitations hasTeamPlan={false} isDisabled={isPending} />
              <PausedSchedulesNotice count={pausedWorkflowSchedules} />

              <div className="relative mt-2 w-full">
                {isLoading || trial.isLoading ? (
                  <div className="grid w-full grid-cols-1 gap-4 px-4 md:grid-cols-3 md:px-0">
                    <Skeleton className="h-[26rem] rounded-2xl" />
                    <Skeleton className="h-[26rem] rounded-2xl" />
                    <Skeleton className="h-[26rem] rounded-2xl" />
                  </div>
                ) : plans.length === 0 ? (
                  <div className="flex flex-col items-center gap-3">
                    <p className="text-center text-body text-foreground-tertiary">
                      Subscriptions are temporarily unavailable. Please try
                      again shortly.
                    </p>
                    <Button
                      variant="secondary"
                      size="small"
                      onClick={retryLoadPlans}
                      loading={isRetryingPlans}
                    >
                      Retry
                    </Button>
                  </div>
                ) : !trialOffer ? (
                  <div className="space-y-4">
                    <PaywallPlanChoices
                      plans={plans}
                      cycle={selectedCycle}
                      onCycle={setSelectedCycle}
                      onSelect={handleSelectPlan}
                      pending={isPending || mayGiveWay}
                      selectedTier={selectedTier}
                    />
                    {!trial.trial?.eligible && (
                      <TrialCardContent
                        returnTo="billing"
                        controller={trialHere}
                      />
                    )}
                  </div>
                ) : (
                  <SubscriptionPlans
                    // The modal renders its own title above, so the organism
                    // contributes only the billing toggle.
                    header={null}
                    plans={plans}
                    country={country}
                    billing={selectedCycle}
                    onBillingChange={setSelectedCycle}
                    onSelectPlan={handleSelectPlan}
                    isUpdatingTier={isPending || mayGiveWay}
                    selectedPlan={selectedTier}
                    trialOffer={trialOffer}
                    onStartTrial={trial.startTrial}
                    isStartingTrial={trial.isStarting}
                    trialError={trial.error}
                    trialStatus={
                      !trialOffer && (
                        <TrialCardContent
                          returnTo="billing"
                          controller={trialHere}
                        />
                      )
                    }
                  />
                )}
              </div>
            </>
          )}
        </div>
        <Button
          variant="ghost"
          className="mt-3 w-full"
          disabled={isCreating}
          onClick={handleClose}
        >
          {teamPlan ? "See personal plans" : "Back to billing"}
        </Button>
        {teamPlan ? (
          <div className="flex w-full flex-wrap justify-center gap-1">
            {accountActions}
          </div>
        ) : null}
        {/* One for both places, or it would close with what was filled in when
            the plan comes or goes. Inside the content, so that it is a layer of
            the paywall and a press in it isn't one outside. */}
        {canDeleteAccount ? (
          <DeleteAccountFlow
            source="paywall"
            open={deletion.isFlowOpen}
            onOpenChange={deletion.handleFlowOpenChange}
          />
        ) : null}
      </Dialog.Content>
      {pendingTier && pendingTierLabel ? (
        <SwitchTierDialog
          isOpen={pendingTier !== null}
          onOpenChange={(open) => {
            if (!open) cancelPendingTier();
          }}
          targetTierLabel={pendingTierLabel}
          title={`Switch to ${pendingTierLabel}?`}
          confirmLabel={`Switch to ${pendingTierLabel}`}
          body="Your current Stripe subscription will be modified — you may be charged or refunded the prorated difference. Continue?"
          isSaving={isPending}
          onConfirm={() => {
            void confirmPendingTier();
          }}
        />
      ) : null}
    </Dialog>
  );
}
