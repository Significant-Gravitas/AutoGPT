"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useEffect } from "react";

import { getGetV1ListAllExecutionsQueryKey } from "@/app/api/__generated__/endpoints/graphs/graphs";
import { getTeamScopedQueryKey } from "@/components/contextual/TeamPicker/helpers";
import { refetchAfterReconnect } from "@/hooks/useExecutionEvents";
import { useBackendAPI } from "@/lib/autogpt-server-api/context";

interface Args {
  orgID: string;
  teamID: string;
}

/** Reads the team's runs again once a lost connection is back: a run that
 *  finished meanwhile would stay "Running". What the app does by itself then
 *  covers only the open workspace's list. */
export function useRunsAfterReconnect({ orgID, teamID }: Args) {
  const api = useBackendAPI();
  const queryClient = useQueryClient();

  useEffect(
    () =>
      api.onWebSocketReconnect(() =>
        refetchAfterReconnect(
          queryClient,
          getTeamScopedQueryKey(
            getGetV1ListAllExecutionsQueryKey(),
            orgID,
            teamID,
          ),
        ),
      ),
    [api, queryClient, orgID, teamID],
  );
}
