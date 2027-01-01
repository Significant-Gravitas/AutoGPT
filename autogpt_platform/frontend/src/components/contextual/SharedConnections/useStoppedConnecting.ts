import {
  planLineSentence,
  type PlanLinePlace,
} from "@/app/(platform)/components/PlanLine/plan-line-words";
import { useOrgWork } from "@/services/org-team/useOrgWork";

/** Why nothing new can be connected for the organization or its teams, nor
 *  turned on for an expert: its plan ended, was canceled or is missing. Null
 *  while it can. */
export function useStoppedConnecting(orgID: string) {
  const { stoppedPlan: plan, orgName } = useOrgWork(orgID);
  const say = (place: PlanLinePlace) =>
    plan && planLineSentence({ plan, orgName, place, areChatsOff: true });
  return {
    stopped: say("connect"),
    stoppedGetting: say("get"),
    stoppedSwitching: say("switches"),
  };
}
