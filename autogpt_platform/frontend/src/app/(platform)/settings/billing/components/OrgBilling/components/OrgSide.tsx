import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";

import { ORG_SIDE_CLOSING, OWN_SIDE_CLOSING } from "../helpers";
import type { useOrgBilling } from "../useOrgBilling";
import { ChargesCard } from "./ChargesCard/ChargesCard";
import { ClosingLine } from "./ClosingLine";
import { PlanCard } from "./PlanCard/PlanCard";
import { SpendCard } from "./SpendCard/SpendCard";
import { SpendPart } from "./SpendPart";

interface Props {
  billing: ReturnType<typeof useOrgBilling>;
}

// What the organization has and where it went, for those who look after its
// plan.
export function OrgSide({ billing }: Props) {
  const { spend, orgName, isPlanLoading, opensAtCharges } = billing;
  return (
    <div className="flex flex-col gap-5">
      <PlanSection billing={billing} />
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
