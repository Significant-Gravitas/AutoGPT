import type { ChatParticipantsResponse } from "@/app/api/__generated__/models/chatParticipantsResponse";
import type { SessionSummaryResponse } from "@/app/api/__generated__/models/sessionSummaryResponse";

import { personLabel } from "@/app/(platform)/copilot/sharing/helpers";

/** The most chats one request returns; a team place shows that many. */
export const TEAM_CHAT_LIMIT = 100;

/** A person's own chats in a team, then the chats there shared with them. */
export function splitChats(sessions: SessionSummaryResponse[]) {
  return {
    own: sessions.filter((session) => !session.is_multiplayer),
    shared: sessions.filter((session) => session.is_multiplayer),
  };
}

export function chatTitle(session: SessionSummaryResponse) {
  return session.title?.trim() || "Untitled chat";
}

/** Everyone else in a shared chat, by name, else email. */
export function otherPeople(
  people: ChatParticipantsResponse | undefined,
  currentUserId: string | null,
) {
  return (people?.participants ?? [])
    .filter((person) => person.user_id !== currentUserId)
    .map(personLabel);
}

export function formatChatDate(value: string) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleDateString(undefined, { month: "short", day: "numeric" });
}
