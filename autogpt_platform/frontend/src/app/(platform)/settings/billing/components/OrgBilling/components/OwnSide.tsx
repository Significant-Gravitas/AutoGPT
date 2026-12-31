import { hasAllowance, OWN_SIDE_CLOSING } from "../helpers";
import type { useOrgBilling } from "../useOrgBilling";
import { AllowanceCard } from "./AllowanceCard";
import { ChargesCard } from "./ChargesCard/ChargesCard";
import { ClosingLine } from "./ClosingLine";
import { PlanSection } from "./OrgSide";
import { SpendPart } from "./SpendPart";
import { WorkCard } from "./SpendCard/WorkCard";

interface Props {
  billing: ReturnType<typeof useOrgBilling>;
}

// The viewer's own use: all of the page for a member. Also for someone who
// manages teams while the month's spend can't be read, which would say so: the
// charges are then as the server sends them, their teams' among them.
export function OwnSide({ billing }: Props) {
  const { plan, orgName, looksAfterPlan, managedTeams, isPlanLoading } =
    billing;
  return (
    <div className="flex flex-col gap-5">
      {looksAfterPlan && !plan ? <PlanSection billing={billing} /> : null}
      {hasAllowance(plan) ? <AllowanceCard /> : null}
      <SpendPart spend={billing.spend} title="What your work used">
        <WorkCard orgName={orgName} />
        {looksAfterPlan ? null : (
          <ChargesCard
            isYours={managedTeams !== null}
            scrollsIntoView={billing.opensAtCharges && !isPlanLoading}
          />
        )}
      </SpendPart>
      <ClosingLine>{OWN_SIDE_CLOSING}</ClosingLine>
    </div>
  );
}
