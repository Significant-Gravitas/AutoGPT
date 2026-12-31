import { getListTeamExpertsQueryOptions } from "@/app/api/__generated__/endpoints/experts/experts";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { retryUnlessClosed } from "@/services/experts/team-experts-closed";
import type { Team } from "@/services/org-team/store";
import { useQueries, useQueryClient } from "@tanstack/react-query";

/** The first of the teams, in their order, that has experts. General can't have
 *  any yet, so it isn't asked. */
export function useFirstTeamWithExperts(teams: Team[], isAsked: boolean) {
  const queryClient = useQueryClient();
  const others = isAsked ? teams.filter(({ isDefault }) => !isDefault) : [];
  const answers = useQueries({
    queries: others.map((team) =>
      getListTeamExpertsQueryOptions(team.orgId, team.id, {
        query: { select: okData, retry: retryUnlessClosed(queryClient) },
        request: getTenantRequestInit(team.orgId, null),
      }),
    ),
  });

  for (const [index, { data, isPending, failureCount }] of answers.entries()) {
    if (data?.experts.length) return { isLooking: false, team: others[index] };
    // One that failed is asked again, but holds the page up no longer.
    if (isPending && failureCount === 0) return { isLooking: true, team: null };
  }
  return { isLooking: false, team: null };
}
