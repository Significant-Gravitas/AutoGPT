import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";

import { needsAttention } from "../../PlanContact/email-button";
import { hasAllowance, ORG_SIDE_CLOSING, OWN_SIDE_CLOSING } from "../helpers";
import type { useOrgBilling } from "../useOrgBilling";
import { ChargesCard } from "./ChargesCard/ChargesCard";
import { ClosingLine } from "./ClosingLine";
import { PlanCard } from "./PlanCard/PlanCard";
import { SpendCard } from "./SpendCard/SpendCard";
import { YourUseCard } from "./YourUseCard/YourUseCard";

interface Props {
  billing: ReturnType<typeof useOrgBilling>;
}

// What the organization has and where it went, for those who look after its
// plan.
export function OrgSide({ billing }: Props) {
  const { plan, orgName, isPlanLoading, opensAtCharges } = billing;
  // The person came for their own use, unless the plan needs something.
  const isPlanFirst = plan !== undefined && needsAttention(plan);
  const yourUse =
    plan?.state === "none" ? null : (
      <YourUseCard
        hasAllowance={!plan || hasAllowance(plan)}
        onOpen={() => billing.setSide("you")}
      />
    );

  return (
    <div className="flex flex-col gap-5">
      {isPlanFirst ? null : yourUse}
      <PlanSection billing={billing} />
      {isPlanFirst ? yourUse : null}
      {plan?.state === "none" ? (
        <ClosingLine>{OWN_SIDE_CLOSING}</ClosingLine>
      ) : (
        <>
          <SpendCard orgName={orgName} />
          <ChargesCard scrollsIntoView={opensAtCharges && !isPlanLoading} />
          <ClosingLine>{ORG_SIDE_CLOSING}</ClosingLine>
        </>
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
