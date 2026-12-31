import { parseAsString, useQueryState } from "nuqs";
import { useState } from "react";

import { useOrgPeople } from "@/services/org-team/useOrgPeople";
import { useOrgPlan } from "@/services/org-team/useOrgPlan";

import { useOrgTeams } from "../../useOrgTeams";
import { useSpendPart } from "../../useSpendPart";
import { firstName } from "@/components/contextual/PlanContact/message";
import { managedTeams, wholeTeams } from "./components/SpendCard/spend-scope";
import type { BillingSide, ManagedTeam } from "./helpers";

export function useOrgBilling() {
  const { plan, orgName, updatedAt, isLoading, retry } = useOrgPlan();
  const people = useOrgPeople();
  const { teams, isAnswered: areTeamsAnswered } = useOrgTeams();
  const spend = useSpendPart({ plan, isPlanLoading: isLoading });
  const [tab, setTab] = useQueryState("tab", parseAsString);

  const { viewer } = people;
  const managed = managedTeams(teams, spend.ever ? wholeTeams(spend.ever) : []);
  // Until it is, a tab's name and the closing line could still change. Known
  // once, it stays known, also when a month that failed answers after all and
  // only then says that there are teams: the cards mustn't give way to waiting.
  const [wasKnown, setWasKnown] = useState(false);
  const isManagingKnown =
    spend.isScopeKnown && (!spend.seesTeams || areTeamsAnswered);
  if (isManagingKnown && !wasKnown) setWasKnown(true);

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
    managedTeams: spend.seesTeams
      ? whichTeams(managed, spend.ever !== undefined)
      : null,
    isManagingKnown: isManagingKnown || wasKnown,
    spend,
    side: (tab === "you" ? "you" : "org") as BillingSide,
    setSide: (side: string) => void setTab(side === "you" ? "you" : null),
    // `?tab=automation-credits` links land on the charges.
    opensAtCharges: tab === "automation-credits",
  };
}

// The teams somebody manages. Null for someone who manages none, or whose teams
// can't be named: a team's own billing manager is known by its spend alone, and
// there never was any. Empty while the spend of all days can't be read: one of
// their teams may be missing then, so none is named and nothing left out.
function whichTeams(managed: ManagedTeam[], isWhole: boolean) {
  if (!isWhole) return [];
  return managed.length > 0 ? managed : null;
}
