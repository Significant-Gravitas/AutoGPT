import {
  getGetTeamExpertQueryKey,
  getListTeamExpertsQueryKey,
} from "@/app/api/__generated__/endpoints/experts/experts";
import { getGetHomeDashboardQueryKey } from "@/app/api/__generated__/endpoints/home/home";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { QueryClient } from "@tanstack/react-query";

type Expert = Pick<TeamExpert, "id" | "organization_id" | "team_id">;

/** What lists a team's experts: its own list, and Home. */
export function invalidateTeamExpertLists(
  queryClient: QueryClient,
  { organization_id, team_id }: Expert,
) {
  return Promise.all([
    queryClient.invalidateQueries({
      queryKey: getListTeamExpertsQueryKey(organization_id, team_id),
    }),
    queryClient.invalidateQueries({ queryKey: getGetHomeDashboardQueryKey() }),
  ]);
}

/** One of them changed: its own page reads it too. */
export function invalidateTeamExpert(queryClient: QueryClient, expert: Expert) {
  return Promise.all([
    invalidateTeamExpertLists(queryClient, expert),
    queryClient.invalidateQueries({
      queryKey: getGetTeamExpertQueryKey(
        expert.organization_id,
        expert.team_id,
        expert.id,
      ),
    }),
  ]);
}

/** One of them was fired. Its own page isn't asked now, which would answer that
 *  it is gone, but the next time it is opened. */
export function invalidateFiredTeamExpert(
  queryClient: QueryClient,
  expert: Expert,
) {
  return Promise.all([
    invalidateTeamExpertLists(queryClient, expert),
    queryClient.invalidateQueries({
      queryKey: getGetTeamExpertQueryKey(
        expert.organization_id,
        expert.team_id,
        expert.id,
      ),
      refetchType: "none",
    }),
  ]);
}
