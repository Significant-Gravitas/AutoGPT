import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { useNowMinute } from "@/hooks/useNowMinute";
import { useOrgPlanStatus } from "@/services/org-team/useOrgPlanStatus";

import { hasStopped } from "../../../PlanContact/owner-message";
import { teamTabLabel } from "../../helpers";
import { memberNotice } from "../../member-words";
import type { useOrgBilling } from "../../useOrgBilling";
import { BillingPage } from "../BillingPage";
import { BillingSides } from "../BillingSides";
import { PlanSection } from "../OrgSide";
import { OwnSide } from "../OwnSide";
import { StoppedPlanCard } from "./StoppedPlanCard";
import { TeamSide } from "./TeamSide";

interface Props {
  billing: ReturnType<typeof useOrgBilling>;
}

// Billing for someone who doesn't look after the plan: their own use, and the
// spend of the teams they manage beside it. The plan shows only once it needs
// something of them.
export function MemberBilling({ billing }: Props) {
  const { plan, orgName, ownerName, managedTeams, isManagingKnown } = billing;
  const now = new Date(useNowMinute());
  const { status } = useOrgPlanStatus();
  const { badge, sentence } = memberNotice({
    plan,
    status,
    orgName,
    ownerName,
    now,
  });

  return (
    <BillingPage sentence={sentence} badge={badge}>
      {plan && hasStopped(plan) ? (
        <StoppedPlanCard plan={plan} orgName={orgName} />
      ) : !plan || plan.state === "not_required" ? (
        <PlanSection billing={billing} />
      ) : null}
      {plan?.state === "none" ? (
        <OwnSide billing={billing} />
      ) : !isManagingKnown ? (
        <Skeleton className="h-72 w-full rounded-2xl" />
      ) : managedTeams ? (
        <BillingSides
          side={billing.side}
          onSideChange={billing.setSide}
          own={<OwnSide billing={billing} />}
          label={teamTabLabel(managedTeams)}
        >
          <TeamSide billing={billing} teams={managedTeams} />
        </BillingSides>
      ) : (
        <OwnSide billing={billing} />
      )}
    </BillingPage>
  );
}
