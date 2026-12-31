"use client";

import { useQueryClient } from "@tanstack/react-query";

import { getGetV1ListAllExecutionsQueryKey } from "@/app/api/__generated__/endpoints/graphs/graphs";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { getTeamScopedQueryKey } from "@/components/contextual/TeamPicker/helpers";
import {
  EXECUTION_REFETCH_THROTTLE_MS,
  refetchAfterReconnect,
  useExecutionEvents,
} from "@/hooks/useExecutionEvents";

interface Args {
  orgID: string;
  teamID: string;
  workflows: LibraryAgent[];
}

/** Reads the team's runs again whenever one of its workflows starts, moves on
 *  or finishes, and once a lost connection is back, so that no card stays
 *  "Running". */
export function useLiveRuns({ orgID, teamID, workflows }: Args) {
  const queryClient = useQueryClient();
  const runsKey = getTeamScopedQueryKey(
    getGetV1ListAllExecutionsQueryKey(),
    orgID,
    teamID,
  );

  useExecutionEvents({
    // Another team can share a workflow with this one. Its runs aren't in this
    // team's list, and the server lets only that team's members follow them.
    graphScopes: workflows
      .filter((workflow) => workflow.team_id === teamID)
      .map((workflow) => ({
        graphId: workflow.graph_id,
        organizationId: orgID,
        teamId: teamID,
      })),
    throttleMs: EXECUTION_REFETCH_THROTTLE_MS,
    onExecutionUpdate: () =>
      void queryClient.invalidateQueries({ queryKey: runsKey }),
    onReconnect: () => refetchAfterReconnect(queryClient, runsKey),
  });
}
