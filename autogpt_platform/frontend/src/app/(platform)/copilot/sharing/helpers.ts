export const LEFT_CHAT_LABEL = "Someone who left this chat";

export interface ChatAuthors {
  currentUserId: string;
  ownerUserId: string;
  namesById: ReadonlyMap<string, string>;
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
