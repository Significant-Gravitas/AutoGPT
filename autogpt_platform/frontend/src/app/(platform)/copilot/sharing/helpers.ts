import type { ChatParticipantsResponse } from "@/app/api/__generated__/models/chatParticipantsResponse";

export const LEFT_CHAT_LABEL = "Someone who left this chat";

interface Person {
  name?: string | null;
  email?: string | null;
}

/** What a person is called in a chat: their name, else their email. */
export function personLabel(person: Person) {
  return person.name?.trim() || person.email?.trim() || "Someone";
}

export interface ChatAuthors {
  currentUserId: string;
  ownerUserId: string;
  namesById: ReadonlyMap<string, string>;
}

/** Who wrote what in a multiplayer chat, once its people are known. */
export function getChatAuthors(
  people: ChatParticipantsResponse | undefined,
  currentUserId: string | null,
): ChatAuthors | null {
  if (!people?.is_multiplayer || !currentUserId) return null;
  return {
    currentUserId,
    ownerUserId: people.owner_user_id,
    namesById: new Map(
      people.participants.map((person) => [
        person.user_id,
        personLabel(person),
      ]),
    ),
  };
}

/** The name above someone else's message. None on your own messages, nor on
 *  one not read back from the server yet; an older row without an author is
 *  the creator's. */
export function getAuthorLabel(
  authorUserId: string | null | undefined,
  authors: ChatAuthors | null,
) {
  if (!authors || authorUserId === undefined) return null;
  const author = authorUserId ?? authors.ownerUserId;
  if (author === authors.currentUserId) return null;
  return authors.namesById.get(author) ?? LEFT_CHAT_LABEL;
}
