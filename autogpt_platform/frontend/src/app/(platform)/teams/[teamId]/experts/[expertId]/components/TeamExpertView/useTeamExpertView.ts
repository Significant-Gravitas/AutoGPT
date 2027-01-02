import { useQueryClient } from "@tanstack/react-query";

import { useReadSouls } from "@/app/(platform)/experts/components/SoulDrawer/useKeptSoul";
import { useGetTeamExpert } from "@/app/api/__generated__/endpoints/experts/experts";
import { useGetV2GetWorkspaceDetails } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { retryUnless } from "@/lib/react-query/retry-unless";

import { hasChangedSince, msUntilItChanges } from "../../helpers";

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
    query: {
      select: okData,
      retry,
      // At the next moment that changes what the page says, or on coming back to
      // it after that, however fresh the answer is.
      refetchInterval: ({ state }) =>
        msUntilItChanges(okData(state.data) ?? null, state.dataUpdatedAt),
      refetchOnWindowFocus: ({ state }) =>
        hasChangedSince(okData(state.data) ?? null, state.dataUpdatedAt)
          ? "always"
          : true,
    },
    request: getTenantRequestInit(orgID, null),
  });
  const teamQuery = useGetV2GetWorkspaceDetails(orgID, teamID, {
    query: { select: okData, retry },
  });
  const isTeamHidden = isHidden(teamQuery.error);
  // Its team says where to look for it, so that has to be read first.
  const isExpertHidden = isHidden(expertQuery.error) && teamQuery.isSuccess;

  const expert = expertQuery.data?.expert ?? null;
  useReadSouls(expert ? [expert] : [], expertQuery.dataUpdatedAt);

  return {
    expert,
    permissions: expertQuery.data?.permissions ?? null,
    limitsUsed: expertQuery.data?.limits_used ?? null,
    waitsForApproval: expertQuery.data?.waits_for_spend_approval ?? false,
    // Also when that failed: the time moves on, whatever is shown.
    askedAt: Math.max(expertQuery.dataUpdatedAt, expertQuery.errorUpdatedAt),
    team: teamQuery.data ?? null,
    isTeamHidden,
    isHidden: isExpertHidden,
    isError:
      teamQuery.isError ||
      (expertQuery.isError && !isHidden(expertQuery.error)),
    refetch: () =>
      void Promise.all([expertQuery.refetch(), teamQuery.refetch()]),
  };
}
