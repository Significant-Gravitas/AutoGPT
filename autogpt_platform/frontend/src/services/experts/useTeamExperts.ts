import { useListTeamExperts } from "@/app/api/__generated__/endpoints/experts/experts";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { useQueryClient } from "@tanstack/react-query";
import { isTeamExpertsClosed, retryUnlessClosed } from "./team-experts-closed";

/** How often a list of experts asks again while one is being set up. */
export const SETUP_POLL_MS = 2_000;

/** A team's experts, and what the reader may do with them. Null ids ask
 *  nothing. */
export function useTeamExperts(orgID: string | null, teamID: string | null) {
  const queryClient = useQueryClient();
  const query = useListTeamExperts(orgID ?? "", teamID ?? "", {
    query: {
      enabled: orgID !== null && teamID !== null,
      select: okData,
      retry: retryUnlessClosed(queryClient),
      refetchInterval: ({ state }) =>
        !isTeamExpertsClosed(state.error) &&
        okData(state.data)?.experts.some(
          (expert) => expert.setup_status === "installing",
        )
          ? SETUP_POLL_MS
          : false,
    },
    request: getTenantRequestInit(orgID, null),
  });

  return {
    experts: query.data?.experts ?? null,
    /** The server's word on it: draw a control only for what is true here. */
    permissions: query.data?.permissions ?? null,
    /** When the server said so. */
    readAt: query.dataUpdatedAt,
    isClosed: isTeamExpertsClosed(query.error),
    isLoading: query.isPending,
    isError: query.isError,
    retry: () => void query.refetch(),
  };
}
