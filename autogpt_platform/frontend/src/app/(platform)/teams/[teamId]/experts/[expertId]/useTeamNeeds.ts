import { useGetHomeDashboard } from "@/app/api/__generated__/endpoints/home/home";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { okData } from "@/app/api/helpers";
import { findNeeds, isPause } from "@/services/experts/read-pause";

/** What the expert needs from whoever manages it, from Home's list. */
export function useTeamNeeds(expert: TeamExpert, canManage: boolean) {
  const { data, isFetching } = useGetHomeDashboard({
    query: {
      enabled: canManage,
      staleTime: 0,
      select: (response) =>
        findNeeds(okData(response)?.attention ?? [], expert.id),
    },
  });
  // The list can be a moment behind the expert.
  const isPaused = expert.paused_at !== null;
  const needs = (data ?? []).filter((item) => isPaused || !isPause(item));

  return {
    needs,
    /** It is paused, and no card offers to resume it. */
    lacksResume: canManage && isPaused && !isFetching && !needs.some(isPause),
  };
}
