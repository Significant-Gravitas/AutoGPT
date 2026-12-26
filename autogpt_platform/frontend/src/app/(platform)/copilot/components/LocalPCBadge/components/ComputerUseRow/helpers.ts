import type { ComputerUseStands } from "@/app/api/__generated__/models/computerUseStands";
import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";

/** How computer use goes in this chat, in one line. *who* the chat is with. */
export function describeComputerUse(
  { how, scope, can_stop }: ComputerUseStands,
  who: string,
) {
  if (how === "refused") return "Not allowed in this chat.";
  if (how === "unsupervised")
    return `This chat is Unsupervised, so ${who} doesn't ask.`;
  if (how === "allowed") return `Allowed ${whereItHolds(scope, who)}.`;
  // The check is always Otto's, whichever expert the chat is with.
  if (how === "judged")
    return `${AUTOPILOT_NAME} decides when to ask, ${whereItHolds(scope, who)}.`;
  return can_stop
    ? `${who} asks first, except for actions you allowed before.`
    : `${who} asks first.`;
}

function whereItHolds(scope: ComputerUseStands["scope"], who: string) {
  if (scope === "team") return "in every chat on this computer";
  if (scope === "expert") return `in every chat with ${who} on this computer`;
  return "in this chat";
}
