import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { useOrgPeople } from "@/services/org-team/useOrgPeople";
import { useOrgTeamStore } from "@/services/org-team/store";

import { useCreditsPace } from "@/services/org-team/useCreditsPace";
import { useAutomationCreditsBalance } from "@/services/org-team/useAutomationCreditsBalance";

interface Args {
  plan: OrgPlanResponse | undefined;
  organizationID?: string | null;
  isWriting: boolean;
}

// What a message to AutoGPT says of the organization and of who sends it.
export function usePlanWriter({ plan, organizationID, isWriting }: Args) {
  const { members, viewer, isLoading, ...people } =
    useOrgPeople(organizationID);
  // The balance is read for the open organization alone.
  const isOpenOrg = useOrgTeamStore(
    (state) =>
      organizationID === undefined || organizationID === state.activeOrgID,
  );
  const { balanceCents, isForbidden } = useAutomationCreditsBalance({
    enabled: plan?.can_renew === true && isOpenOrg,
  });
  // The server has the last word, on a role taken away since it was read.
  const canSeeBalance = people.canSeeBalance && isOpenOrg && !isForbidden;
  const { centsPerDay } = useCreditsPace({
    enabled: canSeeBalance && isWriting,
  });

  return {
    // The email counts the members and is signed by one of them.
    isReady: !isLoading,
    memberCount: members.length,
    sender: viewer,
    canSeeBalance,
    // A balance read before the server refused it is still in the cache.
    credits:
      canSeeBalance && balanceCents !== null
        ? { balanceCents, centsPerDay }
        : null,
  };
}
