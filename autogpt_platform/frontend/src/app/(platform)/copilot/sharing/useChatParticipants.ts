import {
  getGetV2ListParticipantsQueryKey,
  useGetV2ListParticipants,
} from "@/app/api/__generated__/endpoints/chat/chat";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";

export interface ChatScope {
  sessionId: string;
  organizationId: string | null;
  teamId: string | null;
}

export function getChatParticipantsQueryKey({
  sessionId,
  organizationId,
  teamId,
}: ChatScope) {
  return getTeamScopedQueryKey(
    getGetV2ListParticipantsQueryKey(sessionId),
    organizationId,
    teamId,
  );
}

/** The people in a chat, asked for in the chat's own organization and team. */
export function useChatParticipants(scope: ChatScope & { enabled: boolean }) {
  return useGetV2ListParticipants(scope.sessionId, {
    query: {
      enabled: scope.enabled && !!scope.sessionId,
      queryKey: getChatParticipantsQueryKey(scope),
      select: (res) => (res.status === 200 ? res.data : undefined),
    },
    request: getTenantRequestInit(scope.organizationId, scope.teamId),
  });
}
