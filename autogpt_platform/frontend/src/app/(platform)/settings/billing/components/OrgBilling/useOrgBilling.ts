import { parseAsString, useQueryState } from "nuqs";

import { useOrgPeople } from "../../useOrgPeople";
import { useOrgPlan } from "../../useOrgPlan";
import { useOrgTeams } from "../../useOrgTeams";
import { firstName } from "../PlanContact/message";
import type { BillingSide } from "./helpers";

export function useOrgBilling() {
  const { plan, orgName, updatedAt, isLoading, retry } = useOrgPlan();
  const people = useOrgPeople();
  const { teams } = useOrgTeams();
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
    ownerName: firstName(plan?.owner_name) || null,
    // Whether the viewer looks after the plan, which decides the page's shape.
    isRoleKnown: plan !== undefined || !people.isLoading,
    looksAfterPlan,
    managesTeams: teams.some((team) => team.is_team_admin),
    side: (tab === "you" ? "you" : "org") as BillingSide,
    setSide: (side: string) => void setTab(side === "you" ? "you" : null),
    // The old address of the charges.
    opensAtCharges: tab === "automation-credits",
  };
}
