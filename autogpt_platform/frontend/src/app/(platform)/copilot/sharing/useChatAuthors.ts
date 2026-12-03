import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { getChatAuthors } from "./helpers";
import { useChatParticipants } from "./useChatParticipants";

interface Args {
  sessionId: string | null;
  organizationId: string | null;
  teamId: string | null;
  isMultiplayer: boolean;
}

/** Who wrote what in the open chat. Null for a chat that is only its
 *  creator's, which reads no people at all. */
export function useChatAuthors({
  sessionId,
  organizationId,
  teamId,
  isMultiplayer,
}: Args) {
  const currentUserId = useAuthStore((state) => state.user?.id ?? null);
  const { data: people } = useChatParticipants({
    sessionId: sessionId ?? "",
    organizationId,
    teamId,
    enabled: isMultiplayer && !!sessionId,
  });
  return getChatAuthors(isMultiplayer ? people : undefined, currentUserId);
}
