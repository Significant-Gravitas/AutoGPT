import { useChatWork } from "@/app/(platform)/components/PlanLine/useChatWork";
import { spendsPlatformBudget } from "@/app/(platform)/copilot/components/usageHelpers";
import { useChatExtras } from "@/app/(platform)/copilot/useChatExtras";
import { useChatPlan } from "@/app/(platform)/copilot/useChatPlan";

interface Args {
  organizationID: string | null;
  sessionID: string | null;
  // What the open chat runs on; undefined until the chat has loaded.
  authProvider: string | undefined;
}

// What a stopped plan keeps the drawer from: the open chat goes by its own AI
// connection, and a new one by the connection it would start on.
export function useDrawerPlan({
  organizationID,
  sessionID,
  authProvider,
}: Args) {
  const { offReason: newTaskOffReason } = useChatWork(organizationID, {
    startsOnSaved: true,
  });
  const chatPlan = useChatPlan({
    organizationID,
    isBlockedWithoutPlan: sessionID
      ? authProvider !== undefined && spendsPlatformBudget(authProvider)
      : newTaskOffReason !== null,
  });
  const { uploadOffReason } = useChatExtras(organizationID);
  return { ...chatPlan, uploadOffReason, newTaskOffReason };
}
