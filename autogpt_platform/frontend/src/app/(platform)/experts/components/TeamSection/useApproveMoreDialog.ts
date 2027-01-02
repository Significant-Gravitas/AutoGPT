import { useGetTeamExpert } from "@/app/api/__generated__/endpoints/experts/experts";
import { useGetV2GetWorkspaceDetails } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";

import { askToApprove } from "./approve-more";

export interface ExpertPlace {
  organization_id: string;
  team_id: string;
  expert_id: string;
}

/** What the question says comes from the expert as it is now: Home's item only has
 *  a sentence. */
export function useApproveMoreDialog(
  { organization_id, team_id, expert_id }: ExpertPlace,
  expertName: string,
  isOpen: boolean,
) {
  const expertQuery = useGetTeamExpert(organization_id, team_id, expert_id, {
    query: { select: okData, enabled: isOpen },
    request: getTenantRequestInit(organization_id, null),
  });
  const teamQuery = useGetV2GetWorkspaceDetails(organization_id, team_id, {
    query: { select: okData, enabled: isOpen },
  });
  const detail = expertQuery.data;
  const budgets = detail?.expert.budgets;

  return {
    // The team's name may be missing, what is approved may not.
    question:
      budgets && !teamQuery.isLoading
        ? askToApprove({
            name: expertName,
            teamName: teamQuery.data?.name ?? null,
            budgets,
            used: detail.limits_used ?? null,
            now: new Date(),
          })
        : null,
    isMissing: expertQuery.isError || (detail !== undefined && !budgets),
    isAsking: expertQuery.isFetching,
    retry: () => void expertQuery.refetch(),
  };
}
