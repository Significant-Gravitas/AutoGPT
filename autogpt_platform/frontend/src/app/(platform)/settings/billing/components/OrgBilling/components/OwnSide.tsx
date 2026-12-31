import { hasAllowance, OWN_SIDE_CLOSING } from "../helpers";
import type { useOrgBilling } from "../useOrgBilling";
import { AllowanceCard } from "./AllowanceCard";
import { ClosingLine } from "./ClosingLine";
import { PlanSection } from "./OrgSide";
import { SpendPart } from "./SpendPart";
import { WorkAndCharges } from "./WorkAndCharges";

interface Props {
  billing: ReturnType<typeof useOrgBilling>;
}

// The viewer's own use: all of the page for a member. Also for someone who
// manages teams while the month's spend can't be read, which would say so.
export function OwnSide({ billing }: Props) {
  const { plan, spend, orgName, looksAfterPlan, isPlanLoading } = billing;
  return (
    <div className="flex flex-col gap-5">
      {looksAfterPlan && !plan ? <PlanSection billing={billing} /> : null}
      {hasAllowance(plan) ? <AllowanceCard /> : null}
      <SpendPart spend={spend} title="What your work used">
        <WorkAndCharges
          orgName={orgName}
          scrollsIntoView={billing.opensAtCharges && !isPlanLoading}
        />
      </SpendPart>
      <ClosingLine>{OWN_SIDE_CLOSING}</ClosingLine>
    </div>
  );
}
