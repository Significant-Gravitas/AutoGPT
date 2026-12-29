import { hasAllowance, OWN_SIDE_CLOSING } from "../helpers";
import type { useOrgBilling } from "../useOrgBilling";
import { AllowanceCard } from "./AllowanceCard";
import { ChargesCard } from "./ChargesCard/ChargesCard";
import { ClosingLine } from "./ClosingLine";
import { PlanSection } from "./OrgSide";

interface Props {
  billing: ReturnType<typeof useOrgBilling>;
}

// The viewer's own use: all of the page for those who don't look after the
// plan.
export function OwnSide({ billing }: Props) {
  const { plan, looksAfterPlan, isPlanLoading, opensAtCharges } = billing;
  return (
    <div className="flex flex-col gap-5">
      {plan && (looksAfterPlan || plan.state === "active") ? null : (
        <PlanSection billing={billing} />
      )}
      {hasAllowance(plan) ? <AllowanceCard /> : null}
      {looksAfterPlan || plan?.state === "none" ? null : (
        <ChargesCard scrollsIntoView={opensAtCharges && !isPlanLoading} />
      )}
      <ClosingLine>{OWN_SIDE_CLOSING}</ClosingLine>
    </div>
  );
}
