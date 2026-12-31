import { useQueryClient } from "@tanstack/react-query";

import { useGetTeamExpert } from "@/app/api/__generated__/endpoints/experts/experts";
import { useGetV2GetWorkspaceDetails } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { retryUnless } from "@/services/experts/team-experts-closed";

interface Args {
  orgID: string;
  teamID: string;
  expertID: string;
}

/** Gone, never there, not theirs to see, or closed for the account: the page
 *  doesn't say which. */
function isHidden(error: unknown) {
  return (
    error instanceof ApiError && (error.status === 404 || error.status === 403)
  );
}

export function useTeamExpertView({ orgID, teamID, expertID }: Args) {
  const retry = retryUnless(useQueryClient(), isHidden);
  const expertQuery = useGetTeamExpert(orgID, teamID, expertID, {
    query: { select: okData, retry },
    request: getTenantRequestInit(orgID, null),
  });
  const teamQuery = useGetV2GetWorkspaceDetails(orgID, teamID, {
    query: { select: okData, retry },
  });

  return {
    expert: expertQuery.data?.expert ?? null,
    permissions: expertQuery.data?.permissions ?? null,
    team: teamQuery.data ?? null,
    isHidden: isHidden(expertQuery.error) || isHidden(teamQuery.error),
    isError: expertQuery.isError || teamQuery.isError,
    refetch: () =>
      void Promise.all([expertQuery.refetch(), teamQuery.refetch()]),
  };
}
