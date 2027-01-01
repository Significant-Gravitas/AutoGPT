import { useListTeamExpertRoutines } from "@/app/api/__generated__/endpoints/experts/experts";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";

/** An expert's routines, for people in its team. */
export function useTeamRoutines(expert: TeamExpert, enabled = true) {
  const query = useListTeamExpertRoutines(
    expert.organization_id,
    expert.team_id,
    expert.id,
    {
      query: {
        enabled,
        select: (response) => okData(response)?.routines,
      },
      request: getTenantRequestInit(expert.organization_id, null),
    },
  );
  return {
    routines: query.data ?? null,
    isError: query.isError,
    /** Also while it is asked again, which is no error any more. */
    isMissing: query.data === undefined && query.errorUpdateCount > 0,
    isAsking: query.isFetching,
    retry: () => void query.refetch(),
  };
}
