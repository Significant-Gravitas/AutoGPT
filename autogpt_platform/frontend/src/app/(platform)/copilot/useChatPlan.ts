import type { StoppedPlan } from "@/services/org-team/plan-status";
import { useOrgWork } from "@/services/org-team/useOrgWork";

interface Args {
  organizationID: string | null;
  // False for a chat on the person's own AI connection, which the server lets
  // through without a plan, though not once the plan has ended.
  isBlockedWithoutPlan: boolean;
}

// The plan that keeps an open chat from taking anything new, if one does.
export function useChatPlan({ organizationID, isBlockedWithoutPlan }: Args) {
  const { stoppedPlan, orgName, isLoading } = useOrgWork(organizationID);
  const isOff =
    stoppedPlan !== null &&
    (stopsEveryChat(stoppedPlan) || isBlockedWithoutPlan);
  return {
    isOff,
    hint: isOff ? hintFor(stoppedPlan, orgName) : null,
    isLoading,
  };
}

// One that has ended, whatever a chat runs on. A missing or canceled plan stops
// only the chats that need one.
export function stopsEveryChat(plan: StoppedPlan | null) {
  return plan?.state === "ended";
}

// "Again" only where there was a plan before.
function hintFor({ state }: StoppedPlan, orgName: string) {
  if (state === "ended") return "Chats start again when the plan is renewed";
  if (state === "canceled")
    return `Chats start again when ${orgName} has a plan`;
  return `Chats start when ${orgName} has a plan`;
}
