import { formatPlanDay } from "@/services/org-team/plan-status";
import { useOrgPlanStatus } from "@/services/org-team/useOrgPlanStatus";

interface Args {
  orgID: string;
  orgName: string;
}

/** "Acme's plan ended on Dec 20", or null while it counts. */
export function usePlanEnded({ orgID, orgName }: Args) {
  const { status, isReadOnly } = useOrgPlanStatus(orgID);
  if (!isReadOnly) return null;
  const since = status?.ends_at ? ` on ${formatPlanDay(status.ends_at)}` : "";
  return `${orgName}'s plan ended${since}`;
}

/** Why nothing new can be connected for the organization or its teams; null
 *  while it can. */
export function useStoppedConnecting(args: Args) {
  const planEnded = usePlanEnded(args);
  return (
    planEnded &&
    `${planEnded}, so nothing new can be connected until it's renewed. Removing still works.`
  );
}
