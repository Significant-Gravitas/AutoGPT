import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";

import { needsAttention } from "../../PlanContact/email-button";
import { hasAllowance, ORG_SIDE_CLOSING, OWN_SIDE_CLOSING } from "../helpers";
import type { useOrgBilling } from "../useOrgBilling";
import { ChargesCard } from "./ChargesCard/ChargesCard";
import { ClosingLine } from "./ClosingLine";
import { PlanCard } from "./PlanCard/PlanCard";
import { SpendCard } from "./SpendCard/SpendCard";
import { SpendPart } from "./SpendPart";
import { YourUseCard } from "./YourUseCard/YourUseCard";

interface Props {
  billing: ReturnType<typeof useOrgBilling>;
}

// What the organization has and where it went, for those who look after its
// plan.
export function OrgSide({ billing }: Props) {
  const { plan, spend, orgName, isPlanLoading, opensAtCharges } = billing;
  // The person came for their own use, unless the plan needs something.
  const isPlanFirst = plan !== undefined && needsAttention(plan);
  // Without a plan there is a use of their own only where there was spend.
  const hasUse =
    spend.state === "shown" || (!isPlanLoading && plan?.state !== "none");
  const yourUse = hasUse ? (
    <YourUseCard
      hasAllowance={isPlanLoading || hasAllowance(plan)}
      onOpen={() => billing.setSide("you")}
    />
  ) : null;

  return (
    <div className="flex flex-col gap-5">
      {isPlanFirst ? null : yourUse}
      <PlanSection billing={billing} />
      {isPlanFirst ? yourUse : null}
      <SpendPart spend={spend} title="Where the credits went">
        <SpendCard orgName={orgName} />
        <ChargesCard scrollsIntoView={opensAtCharges && !isPlanLoading} />
      </SpendPart>
      {spend.state === "loading" ? null : (
        <ClosingLine>
          {spend.state === "none" ? OWN_SIDE_CLOSING : ORG_SIDE_CLOSING}
        </ClosingLine>
      )}
    </div>
  );
}

export function PlanSection({ billing }: Props) {
  const { plan, orgName, updatedAt, isPlanLoading, isPlanError, retryPlan } =
    billing;
  if (isPlanLoading) return <Skeleton className="h-72 w-full rounded-2xl" />;
  if (isPlanError || !plan)
    return <ErrorCard context="your organization's plan" onRetry={retryPlan} />;
  return <PlanCard plan={plan} orgName={orgName} updatedAt={updatedAt} />;
}
