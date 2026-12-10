import type { ChatParticipantsResponse } from "@/app/api/__generated__/models/chatParticipantsResponse";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { SharedCopyRequestHistory } from "@/app/api/__generated__/models/sharedCopyRequestHistory";
import type { UIMessage } from "ai";
import { extractDbSequence } from "../../helpers/convertChatSessionToUiMessages";
import { formatToolName, truncate } from "../../components/GenericTool/helpers";

export const HISTORY_OPTIONS: {
  value: SharedCopyRequestHistory;
  label: string;
}[] = [
  { value: "all", label: "Whole chat" },
  { value: "from_message", label: "From a message" },
  { value: "none", label: "Start fresh" },
];

/** The history a shared copy carries, or null until its first message is
 *  picked. */
export function getHistoryChoice(
  history: SharedCopyRequestHistory,
  fromSequence: number | null,
): { history: SharedCopyRequestHistory; from_sequence?: number } | null {
  if (history !== "from_message") return { history };
  return fromSequence === null
    ? null
    : { history, from_sequence: fromSequence };
}

/** The organization's members who can still be added: not in the chat, and
 *  not you. */
export function getCandidates(
  members: OrgMemberResponse[],
  people: ChatParticipantsResponse,
  currentUserId: string | null,
) {
  const taken = new Set([
    people.owner_user_id,
    ...people.participants.map((person) => person.user_id),
  ]);
  if (currentUserId) taken.add(currentUserId);
  return members.filter((member) => !taken.has(member.user_id));
}

/** A shared copy starts on one of the messages people sent; these are the
 *  ones loaded here, newest first. */
export function getStartOptions(messages: UIMessage[]) {
  return messages
    .flatMap((message) => {
      if (message.role !== "user") return [];
      const sequence = extractDbSequence(message);
      const text = message.parts
        .map((part) => (part.type === "text" ? part.text : ""))
        .join(" ")
        .trim();
      if (sequence === null || !text) return [];
      return [{ value: String(sequence), label: truncate(text, 60) }];
    })
    .reverse();
}

export function describeMessageCount(count: number) {
  if (count === 0) return "No messages go with it.";
  if (count === 1) return "1 message goes with it.";
  return `${count} messages go with it.`;
}

/** The tools whose results the shared messages hold, as the chat names them,
 *  most used first. */
export function describeToolSources(toolsUsed: Record<string, number>) {
  const labels = Object.entries(toolsUsed)
    .sort(([, a], [, b]) => b - a)
    .map(([name]) => formatToolName(name));
  return [...new Set(labels)];
}

export function errorText(error: unknown) {
  return error instanceof Error && error.message
    ? error.message
    : "Please try again.";
}
