"use client";

import {
  getGetExperimentalListLocalExecutorsQueryKey,
  useGetExperimentalListLocalExecutors,
} from "@/app/api/__generated__/endpoints/copilot/copilot";
import type { ExecutorMachine } from "@/app/api/__generated__/models/executorMachine";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";
import { useCopilotTenantScope } from "../CopilotTenantScopeContext";

export const POLL_INTERVAL_MS = 3_000;
const NO_MACHINES: ExecutorMachine[] = [];

interface Args {
  isLooking: boolean;
}

// The person's connected computers, as the organization of the chat has them,
// which may not be the one the nav has open: `refusal` is what it says when it
// doesn't allow its members' own. Asked for only while the person is looking
// at them, where a computer that connects or goes shows up within 3 s.
export function useConnectedComputers({ isLooking }: Args) {
  const scope = useCopilotTenantScope();
  const query = useGetExperimentalListLocalExecutors({
    query: {
      queryKey: getTeamScopedQueryKey(
        getGetExperimentalListLocalExecutorsQueryKey(),
        scope.organizationId,
        scope.teamId,
      ),
      enabled: isLooking,
      refetchInterval: POLL_INTERVAL_MS,
      staleTime: 2_000,
    },
    request: getTenantRequestInit(scope.organizationId, scope.teamId),
  });
  const answer = query.data?.status === 200 ? query.data.data : null;

  return {
    machines: answer?.executors ?? NO_MACHINES,
    refusal: answer?.organization_refusal?.message ?? null,
    hasChecked: query.isSuccess,
    isLoading: query.isLoading,
    isRefreshing: query.isFetching,
    isError: query.isError,
    retry: query.refetch,
  };
}
