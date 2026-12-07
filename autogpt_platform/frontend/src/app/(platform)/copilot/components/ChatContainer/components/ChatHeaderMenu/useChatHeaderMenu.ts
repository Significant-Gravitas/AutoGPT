"use client";

import {
  getV2GetSession,
  usePatchV2UpdateSessionPinned,
  usePatchV2UpdateSessionTitle,
} from "@/app/api/__generated__/endpoints/chat/chat";
import { useExcludeSkillLearningSource } from "@/app/api/__generated__/endpoints/skill-learning/skill-learning";
import { toast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { CHAT_SOURCE_KIND } from "@/services/skill-learning/helpers";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { fetchAndExportChat } from "../../../../helpers/exportChatAsMarkdown";
import { SESSION_GROUPS_QUERY_KEY } from "../../../../sessionGroups";
import { useCopilotUIStore } from "../../../../store";
import {
  SESSION_LIST_QUERY_KEY,
  useSessionList,
} from "../../../../useSessionList";

/** The open chat's own actions, the same ones its row in the sidebar offers. */
export function useChatHeaderMenu(sessionId: string) {
  const queryClient = useQueryClient();
  const { sessions } = useSessionList();
  const session = sessions.find((item) => item.id === sessionId);
  const title = session?.title ?? null;
  const isPinned = !!session?.is_pinned;

  const [isRenaming, setIsRenaming] = useState(false);
  const [isSharing, setIsSharing] = useState(false);
  const [isExporting, setIsExporting] = useState(false);
  const setSessionToDelete = useCopilotUIStore((s) => s.setSessionToDelete);

  function refreshLists() {
    queryClient.invalidateQueries({ queryKey: SESSION_LIST_QUERY_KEY });
    queryClient.invalidateQueries({ queryKey: SESSION_GROUPS_QUERY_KEY });
  }

  function describe(error: unknown) {
    return error instanceof Error ? error.message : "An error occurred";
  }

  const { mutate: setSessionPinned } = usePatchV2UpdateSessionPinned({
    mutation: {
      onSuccess: refreshLists,
      onError: (error) =>
        toast({
          title: "Failed to update chat",
          description: describe(error),
          variant: "destructive",
        }),
    },
  });

  const { mutate: renameSession, isPending: isSavingName } =
    usePatchV2UpdateSessionTitle({
      mutation: {
        onSuccess: () => {
          refreshLists();
          setIsRenaming(false);
        },
        onError: (error) =>
          toast({
            title: "Failed to rename chat",
            description: describe(error),
            variant: "destructive",
          }),
      },
    });

  const { mutate: excludeSource } = useExcludeSkillLearningSource({
    mutation: {
      onSuccess: () =>
        toast({
          title: "Excluded from learning",
          description:
            "This chat will not be used for future skill learning. Skills " +
            "that depended on it were restored or paused.",
        }),
      onError: (error) =>
        toast({
          title: "Could not exclude this chat",
          description:
            error instanceof ApiError
              ? error.message
              : "Nothing has been recorded for this chat yet.",
          variant: "destructive",
        }),
    },
  });

  function togglePin() {
    setSessionPinned({ sessionId, data: { is_pinned: !isPinned } });
  }

  function submitRename(nextTitle: string) {
    const trimmed = nextTitle.trim();
    if (!trimmed || trimmed === title) {
      setIsRenaming(false);
      return;
    }
    renameSession({ sessionId, data: { title: trimmed } });
  }

  async function exportChat() {
    if (isExporting) return;
    setIsExporting(true);
    try {
      await fetchAndExportChat(sessionId, title, getV2GetSession);
      toast({ title: "Chat exported" });
    } catch (error) {
      toast({
        title: "Export failed",
        description:
          error instanceof Error
            ? error.message
            : "Could not export this chat. Please try again.",
        variant: "destructive",
      });
    } finally {
      setIsExporting(false);
    }
  }

  function excludeFromLearning() {
    excludeSource({ sourceKind: CHAT_SOURCE_KIND, sourceRef: sessionId });
  }

  // The sidebar's recent chats own the confirmation dialog for this.
  function requestDelete() {
    setSessionToDelete({ id: sessionId, title });
  }

  return {
    title,
    isPinned,
    togglePin,
    isRenaming,
    setIsRenaming,
    isSavingName,
    submitRename,
    isExporting,
    exportChat,
    isSharing,
    setIsSharing,
    excludeFromLearning,
    requestDelete,
  };
}
