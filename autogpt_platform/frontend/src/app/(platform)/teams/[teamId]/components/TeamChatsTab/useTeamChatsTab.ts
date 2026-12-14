"use client";

import {
  getGetV2ListSessionsQueryKey,
  useGetV2ListSessions,
} from "@/app/api/__generated__/endpoints/chat/chat";
import { okData } from "@/app/api/helpers";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";

import { TEAM_CHAT_LIMIT, splitChats } from "./helpers";

interface Args {
  orgID: string;
  teamID: string;
}

/** The person's chats in one team, asked for with that team's scope: the
 *  server lists only that team's chats when the request names it. */
export function useTeamChatsTab({ orgID, teamID }: Args) {
  const params = { limit: TEAM_CHAT_LIMIT };
  const sessionsQuery = useGetV2ListSessions(params, {
    query: {
      queryKey: getTeamScopedQueryKey(
        getGetV2ListSessionsQueryKey(params),
        orgID,
        teamID,
      ),
      select: okData,
    },
    request: getTenantRequestInit(orgID, teamID),
  });
  const sessions = sessionsQuery.data?.sessions ?? [];
  const total = sessionsQuery.data?.total ?? 0;

  return {
    ...splitChats(sessions),
    hasMore: total > sessions.length,
    isLoading: sessionsQuery.isLoading,
    isError: sessionsQuery.isError,
    refetch: sessionsQuery.refetch,
  };
}
