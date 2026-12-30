import { useState } from "react";

import { toast } from "@/components/molecules/Toast/use-toast";

import { useAutomationCreditsBalance } from "../AutomationCreditsTab/useAutomationCreditsBalance";
import { useTeamPlan } from "../SubscriptionTab/TeamPlan/useTeamPlan";
import { useCreditsPace } from "../../useCreditsPace";
import { useOrgPeople } from "../../useOrgPeople";
import { whoToAsk } from "./owner-message";
import { useEmailAddress } from "./useEmailAddress";

export function usePlanContact() {
  const { plan, orgName } = useTeamPlan();
  const { members, viewer, isLoading, refetch, ...people } = useOrgPeople();
  const { need, seatCount, openEmail, closeEmail } = useEmailAddress();
  const { balanceCents, isForbidden } = useAutomationCreditsBalance({
    enabled: people.canSeeBalance && need !== null,
  });
  // The server has the last word, on a role taken away since it was read.
  const canSeeBalance = people.canSeeBalance && !isForbidden;
  const { centsPerDay } = useCreditsPace({
    enabled: canSeeBalance && need !== null,
  });
  const [isAsking, setIsAsking] = useState(false);

  async function askOwner() {
    setIsAsking(true);
    if (members.length > 0) return;
    const { isError } = await refetch();
    if (!isError) return;
    setIsAsking(false);
    toast({
      title: "Couldn't load whom to ask",
      description: "Please try again.",
      variant: "destructive",
    });
  }

  return {
    // The button waits for the members, but stays while it reads them again.
    plan:
      (isLoading && !isAsking) || plan?.state === "not_required"
        ? undefined
        : plan,
    orgName,
    memberCount: members.length,
    viewer,
    canSeeBalance,
    credits: balanceCents === null ? null : { balanceCents, centsPerDay },
    recipients: plan ? whoToAsk(plan, members) : [],
    need:
      (need === "credits" && !canSeeBalance) ||
      (need === "delete" && !viewer?.is_owner)
        ? null
        : need,
    seatCount,
    openEmail,
    closeEmail,
    isAsking,
    askOwner: () => void askOwner(),
    stopAsking: () => setIsAsking(false),
  };
}
