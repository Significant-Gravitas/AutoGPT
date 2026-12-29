import { useAutomationCreditsBalance } from "../AutomationCreditsTab/useAutomationCreditsBalance";
import { useCreditsPace } from "../../useCreditsPace";
import { useOrgPeople } from "../../useOrgPeople";
import { useOrgPlan } from "../../useOrgPlan";
import { useEmailAddress } from "./useEmailAddress";

export function usePlanContact() {
  const { plan, orgName } = useOrgPlan();
  const { members, viewer, isLoading, ...people } = useOrgPeople();
  const { need, seatCount, openEmail, closeEmail } = useEmailAddress();
  const { balanceCents, isForbidden } = useAutomationCreditsBalance({
    enabled: people.canSeeBalance,
  });
  // The server has the last word, on a role taken away since it was read.
  const canSeeBalance = people.canSeeBalance && !isForbidden;
  const { centsPerDay } = useCreditsPace({
    enabled: canSeeBalance && need !== null,
  });

  return {
    plan,
    // The email counts the members and is signed by one of them.
    isEmailReady: !isLoading,
    orgName,
    memberCount: members.length,
    viewer,
    canSeeBalance,
    credits: balanceCents === null ? null : { balanceCents, centsPerDay },
    need: need === "credits" && !canSeeBalance ? null : need,
    seatCount,
    openEmail,
    closeEmail,
  };
}
