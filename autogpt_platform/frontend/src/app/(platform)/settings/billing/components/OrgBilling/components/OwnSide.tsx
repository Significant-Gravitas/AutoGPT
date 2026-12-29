import { hasAllowance, OWN_SIDE_CLOSING } from "../helpers";
import type { useOrgBilling } from "../useOrgBilling";
import { AllowanceCard } from "./AllowanceCard";
import { ChargesCard } from "./ChargesCard/ChargesCard";
import { ClosingLine } from "./ClosingLine";
import { PlanSection } from "./OrgSide";
import { SpendCard } from "./SpendCard/SpendCard";
import { WorkCard } from "./SpendCard/WorkCard";

interface Props {
  billing: ReturnType<typeof useOrgBilling>;
}

// The viewer's own use: all of the page for those who don't look after the
// plan.
export function OwnSide({ billing }: Props) {
  const { plan, orgName, looksAfterPlan, managesTeams, isPlanLoading } =
    billing;
  const isWholePage = !looksAfterPlan && plan?.state !== "none";
  return (
    <div className="flex flex-col gap-5">
      {plan && (looksAfterPlan || plan.state === "active") ? null : (
        <PlanSection billing={billing} />
      )}
      {hasAllowance(plan) ? <AllowanceCard /> : null}
      {isWholePage && managesTeams ? <SpendCard orgName={orgName} /> : null}
      {plan?.state === "none" ? null : <WorkCard orgName={orgName} />}
      {isWholePage ? (
        <ChargesCard
          scrollsIntoView={billing.opensAtCharges && !isPlanLoading}
        />
      ) : null}
      <ClosingLine>{OWN_SIDE_CLOSING}</ClosingLine>
    </div>
  );
}
