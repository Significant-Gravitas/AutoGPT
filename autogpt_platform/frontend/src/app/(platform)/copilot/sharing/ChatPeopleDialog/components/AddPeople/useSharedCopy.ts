import {
  getGetV2PreviewSharedCopyQueryKey,
  useGetV2PreviewSharedCopy,
  usePostV2CreateSharedCopy,
} from "@/app/api/__generated__/endpoints/chat/chat";
import type { SharedCopyRequestHistory } from "@/app/api/__generated__/models/sharedCopyRequestHistory";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useQueryClient } from "@tanstack/react-query";
import { parseAsString, useQueryState } from "nuqs";
import { useState } from "react";
import { SESSION_LIST_QUERY_KEY } from "../../../../useSessionList";
import type { ChatScope } from "../../../useChatParticipants";
import { errorText, getHistoryChoice } from "../../helpers";

interface Args {
  scope: ChatScope;
  /** A private chat with messages is shared as a new chat. */
  isCopyFlow: boolean;
}

/** Sharing a private chat as a new one: how much history goes with it, what
 *  that carries, and opening the new chat once it exists. */
export function useSharedCopy({ scope, isCopyFlow }: Args) {
  const queryClient = useQueryClient();
  const [, setSessionId] = useQueryState("sessionId", parseAsString);
  const [history, setHistory] = useState<SharedCopyRequestHistory>("all");
  const [fromSequence, setFromSequence] = useState<number | null>(null);
  const request = getTenantRequestInit(scope.organizationId, scope.teamId);
  const choice = getHistoryChoice(history, fromSequence);

  const preview = useGetV2PreviewSharedCopy(scope.sessionId, choice ?? {}, {
    query: {
      enabled: isCopyFlow && choice !== null,
      queryKey: getTeamScopedQueryKey(
        getGetV2PreviewSharedCopyQueryKey(scope.sessionId, choice ?? {}),
        scope.organizationId,
        scope.teamId,
      ),
      select: (res) => (res.status === 200 ? res.data : undefined),
    },
    request,
  });

  const copying = usePostV2CreateSharedCopy({
    request,
    mutation: {
      onSuccess: (response) => {
        if (response.status !== 200) return;
        void queryClient.invalidateQueries({
          queryKey: SESSION_LIST_QUERY_KEY,
        });
        toast({
          title: "Shared as a new chat",
          description: "The chat you shared it from stays private to you.",
        });
        void setSessionId(response.data.session_id);
      },
      onError: (error) => {
        toast({
          title: "Couldn't share this chat",
          description: errorText(error),
          variant: "destructive",
        });
      },
    },
  });

  function share(userIds: string[]) {
    if (!choice) return;
    copying.mutate({
      sessionId: scope.sessionId,
      data: { user_ids: userIds, ...choice },
    });
  }

  return {
    history,
    setHistory,
    fromSequence,
    setFromSequence,
    isChosen: choice !== null,
    preview: preview.data,
    isLoadingPreview: preview.isLoading,
    share,
    isSharing: copying.isPending,
  };
}
