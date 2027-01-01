import { startsWhen } from "@/app/(platform)/components/PlanLine/plan-line-words";
import { useOrgWork } from "@/services/org-team/useOrgWork";

// Why files can't be uploaded, nor voice mode started, in a chat that goes on
// without a plan, on the person's own AI connection. The server refuses both
// there all the same.
export function useChatExtras(organizationID: string | null) {
  const { stoppedPlan, orgName, offReason } = useOrgWork(organizationID);
  return {
    uploadOffReason:
      stoppedPlan && startsWhen("Files can be added", stoppedPlan, orgName),
    voiceOffReason: offReason,
  };
}
