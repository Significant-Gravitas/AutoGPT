import type { UIMessage } from "ai";

/** The text of the user's opening message, and whether it is still the only
 *  thing they have said in this chat. */
export function readOpeningMessage(messages: UIMessage[]) {
  const userMessages = messages.filter((message) => message.role === "user");
  const opening = userMessages[0];
  const text = opening
    ? opening.parts
        .map((part) => (part.type === "text" ? part.text : ""))
        .join("")
        .trim()
    : "";
  return { text, isOnlyMessage: userMessages.length === 1 };
}
