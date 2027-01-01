import { startsWhen } from "@/app/(platform)/components/PlanLine/plan-line-words";
import { useOrgWork } from "@/services/org-team/useOrgWork";

interface Args {
  organizationID: string | null;
  // Off for a chat on the person's own AI connection, which the server lets
  // through without a plan, though not once the plan has ended.
  needsPlan: boolean;
}

// The plan that keeps an open chat from taking anything new, if one does.
export function useChatPlan({ organizationID, needsPlan }: Args) {
  const { stoppedPlan, orgName, isLoading, offReason } =
    useOrgWork(organizationID);
  const isOff =
    stoppedPlan !== null && (stoppedPlan.state === "ended" || needsPlan);
  return {
    isOff,
    offReason: isOff ? offReason : null,
    hint: isOff ? startsWhen("Chats start", stoppedPlan, orgName) : null,
    isLoading,
  };
}
