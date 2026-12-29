import { useState } from "react";

import { useAutomationCreditsBalance } from "../AutomationCreditsTab/useAutomationCreditsBalance";
import { useTeamPlan } from "../SubscriptionTab/TeamPlan/useTeamPlan";
import { useCreditsPace } from "../../useCreditsPace";
import { useOrgPeople } from "../../useOrgPeople";
import { whoToAsk } from "./owner-message";
import { useEmailAddress } from "./useEmailAddress";

export function usePlanContact() {
  const { plan, orgName } = useTeamPlan();
  const { members, viewer, canSeeBalance, isLoading } = useOrgPeople();
  const { need, seatCount, openEmail, closeEmail } = useEmailAddress();
  const { balanceCents } = useAutomationCreditsBalance({
    enabled: canSeeBalance && need !== null,
  });
  const { centsPerDay } = useCreditsPace({
    enabled: canSeeBalance && need !== null,
  });
  const [isAsking, setIsAsking] = useState(false);

  return {
    plan: isLoading || plan?.state === "not_required" ? undefined : plan,
    orgName,
    memberCount: members.length,
    viewer,
    canSeeBalance,
    credits: balanceCents === null ? null : { balanceCents, centsPerDay },
    recipients: plan ? whoToAsk(plan, members) : [],
    need: need === "credits" && !canSeeBalance ? null : need,
    seatCount,
    openEmail,
    closeEmail,
    isAsking,
    setIsAsking,
  };
}
