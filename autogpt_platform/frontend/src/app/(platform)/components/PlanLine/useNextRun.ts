import { useOrgWork } from "@/services/org-team/useOrgWork";

import { pausedUntil } from "./plan-line-words";
import { useChatWork } from "./useChatWork";

interface Options {
  // Its runs are turns of a chat: they go by what the person's chats run on, as
  // the plan's line on the page does.
  isChat?: boolean;
  // It may run a single time. Without a plan the server drops that one at its
  // time, and only an ended plan makes it wait.
  canBeOnce?: boolean;
}

// What a stopped plan makes of a schedule's next run: the words in its place, or
// what goes behind it.
export function useNextRun(
  organizationID?: string | null,
  { isChat = false, canBeOnce = false }: Options = {},
) {
  const { stoppedPlan, orgName } = useOrgWork(organizationID);
  const { offReason } = useChatWork(organizationID, { enabled: isChat });
  if (!stoppedPlan || offReason === null) return { paused: null, onlyIf: "" };
  if (canBeOnce && stoppedPlan.state !== "ended")
    return { paused: null, onlyIf: `, if ${orgName} has a plan by then` };
  return { paused: pausedUntil(stoppedPlan, orgName), onlyIf: "" };
}
