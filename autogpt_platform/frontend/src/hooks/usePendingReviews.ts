import { useState } from "react";
import {
  useGetV2GetPendingReviews,
  useGetV2GetPendingReviewsForChatSession,
  getGetV2GetPendingReviewsForChatSessionQueryKey,
  useGetV2GetPendingReviewsForExecution,
  getGetV2GetPendingReviewsQueryKey,
  getGetV2GetPendingReviewsForExecutionQueryKey,
} from "@/app/api/__generated__/endpoints/executions/executions";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import { okData } from "@/app/api/helpers";
import { isWorkspaceOpen, useOrgTeamStore } from "@/services/org-team/store";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";

export function usePendingReviews() {
  const organizationId = useOrgTeamStore((state) => state.activeOrgID);
  const teamId = useOrgTeamStore((state) => state.activeTeamID);
  const isReady = useOrgTeamStore(isWorkspaceOpen);
  const query = useGetV2GetPendingReviews(undefined, {
    query: {
      enabled: isReady,
      queryKey: getTeamScopedQueryKey(
        getGetV2GetPendingReviewsQueryKey(),
        organizationId,
        teamId,
      ),
    },
    request: getTenantRequestInit(organizationId, teamId, isReady),
  });

  return {
    pendingReviews: okData(query.data) || [],
    isLoading: query.isLoading,
    error: query.error,
    refetch: query.refetch,
  };
}

interface UsePendingReviewsForExecutionOptions {
  enabled?: boolean;
  refetchInterval?: number | false;
}

export function usePendingReviewsForExecution(
  graphExecId: string,
  organizationId: string | null,
  teamId: string | null,
  options?: UsePendingReviewsForExecutionOptions,
) {
  const query = useGetV2GetPendingReviewsForExecution(graphExecId, {
    query: {
      enabled: options?.enabled ?? !!graphExecId,
      queryKey: getTeamScopedQueryKey(
        getGetV2GetPendingReviewsForExecutionQueryKey(graphExecId),
        organizationId,
        teamId,
      ),
      refetchInterval: options?.refetchInterval,
      refetchIntervalInBackground: !!options?.refetchInterval,
    },
    request: getTenantRequestInit(organizationId, teamId),
  });

  return {
    pendingReviews: okData(query.data) || [],
    isLoading: query.isLoading,
    error: query.error,
    refetch: query.refetch,
  };
}

export function usePendingReviewsForChatSession(
  chatSessionId: string,
  organizationId: string | null,
  teamId: string | null,
  options?: UsePendingReviewsForExecutionOptions,
) {
  const query = useGetV2GetPendingReviewsForChatSession(chatSessionId, {
    query: {
      enabled: options?.enabled ?? !!chatSessionId,
      queryKey: getTeamScopedQueryKey(
        getGetV2GetPendingReviewsForChatSessionQueryKey(chatSessionId),
        organizationId,
        teamId,
      ),
      refetchInterval: options?.refetchInterval,
      refetchIntervalInBackground: !!options?.refetchInterval,
    },
    request: getTenantRequestInit(organizationId, teamId),
  });
  const pendingReviews = useLastListed(chatSessionId, okData(query.data));

  return {
    pendingReviews,
    isLoading: query.isLoading,
    isFetching: query.isFetching,
    error: query.error,
    refetch: query.refetch,
  };
}

// The chat's cards as the server last listed them. The page learns a chat's
// organization and team after its id and reads the list under each; a list
// still loading, or one that couldn't be read, doesn't say a card is answered.
function useLastListed(
  chatSessionId: string,
  listed: PendingHumanReviewModel[] | undefined,
) {
  const [last, setLast] = useState({ chatSessionId, reviews: listed });
  if (listed && listed !== last.reviews) {
    setLast({ chatSessionId, reviews: listed });
  }
  const kept = last.chatSessionId === chatSessionId ? last.reviews : undefined;
  return listed ?? kept ?? [];
}
