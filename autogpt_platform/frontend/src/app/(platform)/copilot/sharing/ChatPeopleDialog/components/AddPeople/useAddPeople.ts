import {
  getGetV2GetSessionQueryKey,
  usePostV2AddParticipants,
} from "@/app/api/__generated__/endpoints/chat/chat";
import { useGetV2ListOrganizationMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { ChatParticipantsResponse } from "@/app/api/__generated__/models/chatParticipantsResponse";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { SESSION_LIST_QUERY_KEY } from "../../../../useSessionList";
import {
  getChatParticipantsQueryKey,
  type ChatScope,
} from "../../../useChatParticipants";
import { errorText, getCandidates } from "../../helpers";
import { useSharedCopy } from "./useSharedCopy";

interface Args {
  scope: ChatScope;
  people: ChatParticipantsResponse;
  currentUserId: string | null;
  /** A private chat with messages is shared as a new chat. */
  isCopyFlow: boolean;
}

export function useAddPeople({
  scope,
  people,
  currentUserId,
  isCopyFlow,
}: Args) {
  const queryClient = useQueryClient();
  const [selected, setSelected] = useState<string[]>([]);
  const request = getTenantRequestInit(scope.organizationId, scope.teamId);
  const members = useGetV2ListOrganizationMembers(scope.organizationId ?? "", {
    query: {
      enabled: !!scope.organizationId,
      select: (res) => (res.status === 200 ? res.data : undefined),
    },
    request,
  });
  const copy = useSharedCopy({ scope, isCopyFlow });

  const adding = usePostV2AddParticipants({
    request,
    mutation: {
      onSuccess: (response) => {
        queryClient.setQueryData(getChatParticipantsQueryKey(scope), response);
        void queryClient.invalidateQueries({
          queryKey: SESSION_LIST_QUERY_KEY,
        });
        // The chat turns multiplayer the first time people join it.
        if (!people.is_multiplayer) {
          void queryClient.invalidateQueries({
            queryKey: getGetV2GetSessionQueryKey(scope.sessionId),
          });
        }
        setSelected([]);
        toast({ title: "Added to this chat" });
      },
      onError: (error) => {
        toast({
          title: "Couldn't add them",
          description: errorText(error),
          variant: "destructive",
        });
      },
    },
  });

  function toggle(userId: string) {
    setSelected((current) =>
      current.includes(userId)
        ? current.filter((id) => id !== userId)
        : [...current, userId],
    );
  }

  function submit() {
    if (selected.length === 0) return;
    if (isCopyFlow) copy.share(selected);
    else
      adding.mutate({
        sessionId: scope.sessionId,
        data: { user_ids: selected },
      });
  }

  return {
    candidates: getCandidates(members.data ?? [], people, currentUserId),
    isLoadingMembers: members.isLoading,
    membersError: members.error,
    selected,
    toggle,
    copy,
    canSubmit: selected.length > 0 && (!isCopyFlow || copy.isChosen),
    isSubmitting: adding.isPending || copy.isSharing,
    submit,
  };
}
