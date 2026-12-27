import { skipToken, useQuery } from "@tanstack/react-query";
import { useState } from "react";

import {
  chatKeys,
  getSession,
  isSessionID,
  sessionQueryOptions,
} from "@/lib/api/chat";
import { expertKeys, listExperts } from "@/lib/api/experts";
import { openHome } from "@/features/home/openHome";
import { saveDraft } from "@/features/chat/drafts";
import { avatarSource, avatarTint, roleLine } from "@/features/team/helpers";
import { OTTO_AVATAR_URL, OTTO_NAME, OTTO_ROLE, OTTO_TINT } from "@/lib/otto";

/** `routeSessionID` comes from the URL, which a deep link controls. */
export function useChatScreen(routeSessionID: unknown) {
  const sessionID = isSessionID(routeSessionID) ? routeSessionID : null;
  const [isFilesOpen, setIsFilesOpen] = useState(false);
  // The panel saved text as one chat's draft; a new key starts that chat's
  // composer afresh with it, focused until it is sent.
  const [draft, setDraft] = useState<{ key: number; focus: boolean; sessionID: string } | null>(
    null,
  );
  const detail = useQuery({
    queryKey: chatKeys.session(sessionID ?? ""),
    queryFn: sessionID ? () => getSession(sessionID) : skipToken,
    ...sessionQueryOptions,
  });
  const expertID = detail.data?.expert_id ?? null;
  const experts = useQuery({
    queryKey: expertKeys.list,
    queryFn: listExperts,
    enabled: expertID !== null,
  });

  const expert = experts.data?.find((item) => item.id === expertID);

  function readIdentity() {
    if (!detail.data) return null;
    if (!expertID) {
      return {
        name: OTTO_NAME,
        role: OTTO_ROLE,
        avatar: OTTO_AVATAR_URL,
        tint: OTTO_TINT,
      };
    }
    if (experts.isPending) return null;
    if (!expert)
      return { name: "Expert", role: null, avatar: null, tint: null };
    return {
      name: expert.name,
      role: roleLine(expert),
      avatar: avatarSource(expert),
      tint: avatarTint(expert),
    };
  }

  function newChat() {
    openHome(expertID);
  }

  function openFiles() {
    setIsFilesOpen(true);
  }

  function closeFiles() {
    setIsFilesOpen(false);
  }

  function compose(text: string) {
    if (sessionID) {
      saveDraft(sessionID, text);
      setDraft({ key: Date.now(), focus: true, sessionID });
    }
    setIsFilesOpen(false);
  }

  // Sent, it's spent: the same key keeps the composer as it is, and coming back
  // to this chat later doesn't pull the keyboard up.
  function clearDraft() {
    setDraft((current) => current && { ...current, focus: false });
  }

  return {
    sessionID,
    detail: detail.data,
    isCached: detail.isStale,
    isPending: sessionID !== null && detail.isPending,
    refetch: detail.refetch,
    expertID,
    identity: readIdentity(),
    // Never the "Expert" stand-in: an expert who is gone or still loading has no name.
    recipientName: expertID ? (expert?.name ?? null) : OTTO_NAME,
    newChat,
    isFilesOpen,
    openFiles,
    closeFiles,
    draft: draft?.sessionID === sessionID ? { key: draft.key, focus: draft.focus } : null,
    compose,
    clearDraft,
  };
}
