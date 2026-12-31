import { useListTeamExpertRoutines } from "@/app/api/__generated__/endpoints/experts/experts";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";

/** An expert's routines, for people in its team. */
export function useTeamRoutines(expert: TeamExpert) {
  const query = useListTeamExpertRoutines(
    expert.organization_id,
    expert.team_id,
    expert.id,
    {
      query: {
        select: (response) => okData(response)?.routines,
      },
      request: getTenantRequestInit(expert.organization_id, null),
    },
  );
  return {
    routines: query.data ?? null,
    isError: query.isError,
    retry: () => void query.refetch(),
  };
}
