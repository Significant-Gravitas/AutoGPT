import { parseAsString, useQueryState } from "nuqs";

import { useOrgPeople } from "@/services/org-team/useOrgPeople";
import { useOrgPlan } from "@/services/org-team/useOrgPlan";

import { useOrgTeams } from "../../useOrgTeams";
import { useSpendPart } from "../../useSpendPart";
import { firstName } from "../PlanContact/message";
import { managedTeams, wholeTeams } from "./components/SpendCard/spend-scope";
import type { BillingSide } from "./helpers";

export function useOrgBilling() {
  const { plan, orgName, updatedAt, isLoading, retry } = useOrgPlan();
  const people = useOrgPeople();
  const { teams, isAnswered: areTeamsAnswered } = useOrgTeams();
  const spend = useSpendPart({ plan, isPlanLoading: isLoading });
  const [tab, setTab] = useQueryState("tab", parseAsString);

  const { viewer } = people;
  const { ofTheirTeams } = spend;
  const managed = ofTheirTeams
    ? managedTeams(teams, wholeTeams(ofTheirTeams))
    : [];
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
    // The server's word: a team's own billing manager sees its spend too. Null
    // for someone who manages none, or whose teams can't be named: such a
    // manager is known by their team's spend alone, and there never was any.
    managedTeams: managed.length > 0 ? managed : null,
    // Until then a tab's name and the closing line could still change.
    isManagingKnown: spend.isScopeKnown && (!ofTheirTeams || areTeamsAnswered),
    spend,
    side: (tab === "you" ? "you" : "org") as BillingSide,
    setSide: (side: string) => void setTab(side === "you" ? "you" : null),
    // `?tab=automation-credits` links land on the charges.
    opensAtCharges: tab === "automation-credits",
  };
}
