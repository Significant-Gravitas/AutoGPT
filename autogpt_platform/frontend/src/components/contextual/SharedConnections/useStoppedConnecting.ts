import { planLineSentence } from "@/app/(platform)/components/PlanLine/plan-line-words";
import { useOrgWork } from "@/services/org-team/useOrgWork";

/** Why nothing new can be connected for the organization or its teams: its
 *  plan ended, was canceled or is missing. Null while it can. */
export function useStoppedConnecting(orgID: string) {
  const { stoppedPlan: plan, orgName } = useOrgWork(orgID);
  const stopped =
    plan &&
    planLineSentence({ plan, orgName, place: "connect", areChatsOff: true });
  return { stopped };
}
