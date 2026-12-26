import type { ComputerUseStands } from "@/app/api/__generated__/models/computerUseStands";
import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";

/** How computer use goes in this chat, in one line. *who* the chat is with. */
export function describeComputerUse(
  { how, reach }: ComputerUseStands,
  who: string,
) {
  if (how === "refused") return "Not allowed in this chat.";
  if (how === "unsupervised")
    return `This chat is Unsupervised, so ${who} doesn't ask.`;
  if (how === "allowed") return `Allowed ${whereItHolds(reach, who)}.`;
  // The check is always Otto's, whichever expert the chat is with.
  if (how === "judged")
    return `${AUTOPILOT_NAME} decides when to ask, ${whereItHolds(reach, who)}.`;
  return reach
    ? `${who} asks first, except for actions you allowed before.`
    : `${who} asks first.`;
}

/** In an Unsupervised chat nothing asks, whatever is taken back. */
export function canStopAllowing({ how, reach }: ComputerUseStands) {
  return !!reach && how !== "unsupervised";
}

function whereItHolds(reach: ComputerUseStands["reach"], who: string) {
  if (reach === "team") return "in every chat on this computer";
  if (reach === "expert") return `in every chat with ${who} on this computer`;
  return "in this chat";
}
