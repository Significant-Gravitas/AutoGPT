import { hasAllowance, OWN_SIDE_CLOSING } from "../helpers";
import type { useOrgBilling } from "../useOrgBilling";
import { AllowanceCard } from "./AllowanceCard";
import { ClosingLine } from "./ClosingLine";
import { PlanSection } from "./OrgSide";
import { WorkAndCharges } from "./WorkAndCharges";

interface Props {
  billing: ReturnType<typeof useOrgBilling>;
}

// The viewer's own use: all of the page for a member.
export function OwnSide({ billing }: Props) {
  const { plan, orgName, looksAfterPlan, isPlanLoading, opensAtCharges } =
    billing;
  return (
    <div className="flex flex-col gap-5">
      {looksAfterPlan && !plan ? <PlanSection billing={billing} /> : null}
      {hasAllowance(plan) ? <AllowanceCard /> : null}
      {plan?.state === "none" ? null : (
        <WorkAndCharges
          orgName={orgName}
          scrollsIntoView={opensAtCharges && !isPlanLoading}
        />
      )}
      <ClosingLine>{OWN_SIDE_CLOSING}</ClosingLine>
    </div>
  );
}
