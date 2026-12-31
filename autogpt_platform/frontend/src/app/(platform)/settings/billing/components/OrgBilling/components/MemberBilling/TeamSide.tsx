import {
  hasAllowance,
  teamSideClosing,
  type ManagesTeams,
} from "../../helpers";
import type { useOrgBilling } from "../../useOrgBilling";
import { ClosingLine } from "../ClosingLine";
import { SpendAndCharges } from "../SpendAndCharges";
import { YourUseCard } from "../YourUseCard/YourUseCard";

interface Props {
  billing: ReturnType<typeof useOrgBilling>;
  managing: ManagesTeams;
}

// Where the credits of the teams somebody manages went.
export function TeamSide({ billing, managing }: Props) {
  const { plan, orgName, isPlanLoading, opensAtCharges, setSide } = billing;
  return (
    <div className="flex flex-col gap-5">
      <YourUseCard
        hasAllowance={isPlanLoading || hasAllowance(plan)}
        onOpen={() => setSide("you")}
      />
      <SpendAndCharges
        orgName={orgName}
        managing={managing}
        scrollsIntoView={opensAtCharges && !isPlanLoading}
      />
      <ClosingLine>{teamSideClosing(managing)}</ClosingLine>
    </div>
  );
}
