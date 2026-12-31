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

// The viewer's own use: all of the page for a member.
export function OwnSide({ billing }: Props) {
  const { plan, orgName, looksAfterPlan, managedTeams, isPlanLoading } =
    billing;
  // The list can't be asked for one person's charges, so everyone else would
  // find others' work in it.
  const isAllTheirs = !looksAfterPlan && !managedTeams;
  return (
    <div className="flex flex-col gap-5">
      {looksAfterPlan && !plan ? <PlanSection billing={billing} /> : null}
      {hasAllowance(plan) ? <AllowanceCard /> : null}
      <SpendPart spend={billing.spend} title="What your work used">
        <WorkCard orgName={orgName} />
        {isAllTheirs ? (
          <ChargesCard
            scrollsIntoView={billing.opensAtCharges && !isPlanLoading}
          />
        ) : null}
      </SpendPart>
      <ClosingLine>{OWN_SIDE_CLOSING}</ClosingLine>
    </div>
  );
}
