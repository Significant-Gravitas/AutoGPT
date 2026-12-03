import { useDeleteV2RemoveParticipant } from "@/app/api/__generated__/endpoints/chat/chat";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { useQueryClient } from "@tanstack/react-query";
import { parseAsString, useQueryStates } from "nuqs";
import { SESSION_LIST_QUERY_KEY } from "../../useSessionList";
import {
  getChatParticipantsQueryKey,
  useChatParticipants,
  type ChatScope,
} from "../useChatParticipants";
import { errorText } from "./helpers";

export function useChatPeopleDialog(scope: ChatScope) {
  const queryClient = useQueryClient();
  const currentUserId = useAuthStore((state) => state.user?.id ?? null);
  const [, setChatParams] = useQueryStates({
    sessionId: parseAsString,
    expertId: parseAsString,
  });
  const participants = useChatParticipants({ ...scope, enabled: true });
  const people = participants.data;

  const removal = useDeleteV2RemoveParticipant({
    request: getTenantRequestInit(scope.organizationId, scope.teamId),
    mutation: {
      onSuccess: (response, { participantUserId }) => {
        void queryClient.invalidateQueries({
          queryKey: SESSION_LIST_QUERY_KEY,
        });
        if (participantUserId === currentUserId) {
          toast({ title: "You left the chat" });
          void setChatParams({ sessionId: null, expertId: null });
          return;
        }
        queryClient.setQueryData(getChatParticipantsQueryKey(scope), response);
      },
      onError: (error) => {
        toast({
          title: "Couldn't change who is in this chat",
          description: errorText(error),
          variant: "destructive",
        });
      },
    },
  });

  function remove(userId: string) {
    removal.mutate({
      sessionId: scope.sessionId,
      participantUserId: userId,
    });
  }

  return {
    people,
    isLoading: participants.isLoading,
    loadError: participants.error,
    currentUserId,
    isCreator: !!people && people.owner_user_id === currentUserId,
    remove,
    removingUserId: removal.isPending
      ? (removal.variables?.participantUserId ?? null)
      : null,
  };
}
