import {
  getGetTeamExpertQueryKey,
  getListTeamExpertsQueryKey,
  type listTeamExpertsResponse,
} from "@/app/api/__generated__/endpoints/experts/experts";
import { getGetHomeDashboardQueryKey } from "@/app/api/__generated__/endpoints/home/home";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { forgetDeleted } from "@/lib/react-query/forget-deleted";
import type { QueryClient } from "@tanstack/react-query";

type Expert = Pick<TeamExpert, "id" | "organization_id" | "team_id">;

/** One of a team's experts changed: the team's list, Home and its own page read
 *  it. With "none" its own page is only asked the next time it is opened: once
 *  the expert is fired, the answer would be that it is gone. */
export function invalidateTeamExpert(
  queryClient: QueryClient,
  { id, organization_id, team_id }: Expert,
  refetchType: "active" | "none" = "active",
) {
  return Promise.all([
    queryClient.invalidateQueries({
      queryKey: getListTeamExpertsQueryKey(organization_id, team_id),
    }),
    queryClient.invalidateQueries({ queryKey: getGetHomeDashboardQueryKey() }),
    queryClient.invalidateQueries({
      queryKey: getGetTeamExpertQueryKey(organization_id, team_id, id),
      refetchType,
    }),
  ]);
}

/** One of a team's experts was fired: it is gone at once from the team's list as
 *  it was last read, and with it what was read of the expert. */
export function forgetFiredTeamExpert(
  queryClient: QueryClient,
  { id, organization_id, team_id }: Expert,
) {
  queryClient.setQueriesData<listTeamExpertsResponse>(
    { queryKey: getListTeamExpertsQueryKey(organization_id, team_id) },
    (list) =>
      list?.status === 200
        ? {
            ...list,
            data: {
              ...list.data,
              experts: list.data.experts.filter((expert) => expert.id !== id),
            },
          }
        : list,
  );
  forgetDeleted(
    queryClient,
    getGetTeamExpertQueryKey(organization_id, team_id, id)[0],
  );
}
