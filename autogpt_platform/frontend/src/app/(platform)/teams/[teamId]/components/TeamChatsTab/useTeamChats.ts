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

import { TEAM_CHAT_LIMIT, ownChats } from "./helpers";

interface Args {
  orgID: string;
  teamID: string;
}

/** The person's chats in one team, asked for with that team's scope: the
 *  server lists only that team's chats when the request names it. */
export function useTeamChats({ orgID, teamID }: Args) {
  const params = { limit: TEAM_CHAT_LIMIT };
  const query = useGetV2ListSessions(params, {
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
  const sessions = query.data?.sessions ?? [];
  const chats = ownChats(sessions);

  return {
    chats,
    total: (query.data?.total ?? 0) - (sessions.length - chats.length),
    // The server has older ones than this request returned.
    hasOlder: (query.data?.total ?? 0) > sessions.length,
    isLoading: query.isLoading,
    isError: query.isError,
    refetch: query.refetch,
  };
}
