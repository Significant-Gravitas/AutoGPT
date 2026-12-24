"use client";

import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { TrialCard } from "@/components/organisms/TrialCard/TrialCard";
import { TrialCheckoutConfirmation } from "@/components/organisms/TrialCard/TrialCheckoutConfirmation";
import { PaymentRecoveryCard } from "@/components/organisms/UsageExperience/PaymentRecoveryCard";
import { usePlanScope } from "@/services/org-team/usePlanScope";

import { BillingOffer } from "./BillingOffer";
import { AutopilotUsageCard } from "./AutopilotUsageCard/AutopilotUsageCard";
import { InvoicesCard } from "./InvoicesCard/InvoicesCard";
import { PaymentMethodCard } from "./PaymentMethodCard/PaymentMethodCard";
import { TeamPlan } from "./TeamPlan/TeamPlan";
import { TrialPlanChoices } from "./TrialPlanChoices/TrialPlanChoices";
import { useSubscriptionTab } from "./useSubscriptionTab";
import { YourPlanCard } from "./YourPlanCard/YourPlanCard";

interface Props {
  isPlanCheckoutReturn?: boolean;
}

export function SubscriptionTab({ isPlanCheckoutReturn = false }: Props) {
  const planScope = usePlanScope();
  if (planScope === "team") return <TeamPlan />;
  if (planScope === "personal")
    return <PersonalPlan isPlanCheckoutReturn={isPlanCheckoutReturn} />;
  // Whose plan counts isn't known yet; the page itself says when it can't be.
  return <Skeleton className="h-40 rounded-2xl" />;
}

function PersonalPlan({ isPlanCheckoutReturn = false }: Props) {
  const {
    showPlan,
    showTrialCard,
    planChoicesOffer,
    isConfirmingPlan,
    isLoading,
    isTrialUnavailable,
    hasPlanChoices,
    paymentFailed,
    payment,
  } = useSubscriptionTab(isPlanCheckoutReturn);
  return (
    <div className="flex flex-col gap-4">
      <TrialCheckoutConfirmation />
      <div className="flex flex-col gap-3 empty:hidden">
        {paymentFailed ? (
          <PaymentRecoveryCard
            payment={payment}
            fallback="Update your payment method below to continue. Your chats, workflows and results are saved."
          />
        ) : null}
        {showTrialCard ? <TrialCard /> : null}
        {isConfirmingPlan ? (
          <Text variant="small" tone="secondary" role="status" className="mx-4">
            Finishing your new plan…
          </Text>
        ) : null}
        {planChoicesOffer ? (
          <TrialPlanChoices offer={planChoicesOffer} />
        ) : null}
      </div>
      {showPlan ? (
        <YourPlanCard
          index={0}
          showUsage
          hideUpgradeActions={isTrialUnavailable}
        />
      ) : null}
      {!showPlan && !isLoading && !paymentFailed ? (
        <div
          className={
            hasPlanChoices || isTrialUnavailable
              ? "grid gap-4"
              : "grid items-stretch gap-4 md:grid-cols-[1.15fr_1fr]"
          }
        >
          <AutopilotUsageCard index={1} />
          {!hasPlanChoices && !isTrialUnavailable ? <BillingOffer /> : null}
        </div>
      ) : null}
      <PaymentMethodCard index={2} />
      <InvoicesCard index={3} />
    </div>
  );
}
