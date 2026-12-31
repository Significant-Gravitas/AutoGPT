"use client";

import {
  getGetV2ListSessionsQueryKey,
  useGetV2ListSessions,
} from "@/app/api/__generated__/endpoints/chat/chat";
import { SESSION_LIST_REFETCH_INTERVAL_MS } from "@/app/(platform)/copilot/useSessionList";
import { okData } from "@/app/api/helpers";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";

/** The most chats one request returns. */
const TEAM_CHAT_LIMIT = 100;

interface Args {
  orgID: string;
  teamID: string;
}

/** The person's own chats in one team, asked for with that team's scope: the
 *  server lists only that team's chats when the request names it. The ones
 *  they share with others are left out, as they have no place here yet. */
export function useTeamChats({ orgID, teamID }: Args) {
  // The box lists by when a chat last moved, pinned or not.
  const params = { limit: TEAM_CHAT_LIMIT, pinned_first: false };
  const query = useGetV2ListSessions(params, {
    query: {
      queryKey: getTeamScopedQueryKey(
        getGetV2ListSessionsQueryKey(params),
        orgID,
        teamID,
      ),
      select: okData,
      // Until every "Working" chat is done, as the sidebar does.
      refetchInterval: ({ state }) =>
        okData(state.data)?.sessions.some((session) => session.is_processing)
          ? SESSION_LIST_REFETCH_INTERVAL_MS
          : false,
    },
    request: getTenantRequestInit(orgID, teamID),
  });
  const sessions = query.data?.sessions ?? [];
  const chats = sessions.filter((session) => !session.is_multiplayer);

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
