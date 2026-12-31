import { parseAsString, useQueryState } from "nuqs";

import { useOrgPeople } from "@/services/org-team/useOrgPeople";
import { useOrgPlan } from "@/services/org-team/useOrgPlan";

import { useManagedTeams } from "../../useManagedTeams";
import { useSpendPart } from "../../useSpendPart";
import { nameOnRecord } from "@/components/contextual/PlanContact/message";
import { ITS_OWNER, type BillingSide } from "./helpers";

export function useOrgBilling() {
  const { plan, orgName, updatedAt, isLoading, retry } = useOrgPlan();
  const people = useOrgPeople();
  const spend = useSpendPart({ plan, isPlanLoading: isLoading });
  const managing = useManagedTeams(spend);
  const [tab, setTab] = useQueryState("tab", parseAsString);

  const { viewer } = people;
  const looksAfterPlan =
    plan?.can_renew ??
    Boolean(viewer?.is_owner || viewer?.is_admin || viewer?.is_billing_manager);

  return {
    plan,
    orgName,
    updatedAt,
    isPlanLoading: isLoading,
    // A plan already read stays when reading it again fails: its card says how
    // old it is.
    isPlanError: !isLoading && !plan,
    retryPlan: () => void retry(),
    ownerName: plan?.owner_name
      ? nameOnRecord(plan.owner_name) || ITS_OWNER
      : null,
    // Whether the viewer looks after the plan, which decides the page's shape.
    isRoleKnown: plan !== undefined || !people.isLoading,
    looksAfterPlan,
    managing,
    spend,
    side: (tab === "you" ? "you" : "org") as BillingSide,
    setSide: (side: string) => void setTab(side === "you" ? "you" : null),
    // `?tab=automation-credits` links land on the charges.
    opensAtCharges: tab === "automation-credits",
  };
}
