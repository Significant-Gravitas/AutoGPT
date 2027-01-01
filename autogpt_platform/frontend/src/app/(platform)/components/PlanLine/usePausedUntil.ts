import { useOrgWork } from "@/services/org-team/useOrgWork";

import { pausedUntil } from "./plan-line-words";
import { useChatWork } from "./useChatWork";

interface Options {
  // Its runs are turns of a chat: they go by what the person's chats run on, as
  // the plan's line on the page does.
  isChat?: boolean;
  // Runs a single time. Without a plan the server drops that one, and only an
  // ended plan makes it wait.
  isOnce?: boolean;
}

// What a schedule says in place of its next run while the server starts none for
// want of a plan, or null.
export function usePausedUntil(
  organizationID?: string | null,
  { isChat = false, isOnce = false }: Options = {},
) {
  const { stoppedPlan, orgName } = useOrgWork(organizationID);
  const { offReason } = useChatWork(organizationID, { enabled: isChat });
  if (!stoppedPlan || offReason === null) return null;
  if (isOnce && stoppedPlan.state !== "ended") return null;
  return pausedUntil(stoppedPlan, orgName);
}
