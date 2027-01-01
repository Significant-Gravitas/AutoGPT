import { parseAsString, useQueryState } from "nuqs";
import { useState } from "react";

import { useOrgPeople } from "@/services/org-team/useOrgPeople";
import { useOrgPlan } from "@/services/org-team/useOrgPlan";

import { useOrgTeams } from "../../useOrgTeams";
import { useSpendPart } from "../../useSpendPart";
import { firstName } from "@/components/contextual/PlanContact/message";
import { managedTeams, wholeTeams } from "./components/SpendCard/spend-scope";
import type { BillingSide, Managing } from "./helpers";

export function useOrgBilling() {
  const { plan, orgName, updatedAt, isLoading, retry } = useOrgPlan();
  const people = useOrgPeople();
  const { teams, isAnswered: areTeamsAnswered } = useOrgTeams();
  const spend = useSpendPart({ plan, isPlanLoading: isLoading });
  const [tab, setTab] = useQueryState("tab", parseAsString);

  const { viewer } = people;
  // Until the teams are known, a tab's name and the closing line could still
  // change. Known once, it stays known, also when a month that failed answers
  // after all and only then says that there are teams: the cards mustn't give
  // way to waiting.
  const [wasKnown, setWasKnown] = useState(false);
  const isManagingKnown =
    spend.isScopeKnown && (!spend.seesTeams || areTeamsAnswered);
  if (isManagingKnown && !wasKnown) setWasKnown(true);

  // A team's own billing manager is known by its spend alone, so the teams can
  // be named only once the spend of all days was read.
  function whichTeams(): Managing {
    if (!isManagingKnown && !wasKnown) return { state: "loading" };
    if (!spend.seesTeams) return { state: "none" };
    if (!spend.ever) return { state: "unnamed" };
    const managed = managedTeams(teams, wholeTeams(spend.ever));
    return managed.length > 0
      ? { state: "named", teams: managed }
      : { state: "none" };
  }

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
    managing: whichTeams(),
    spend,
    side: (tab === "you" ? "you" : "org") as BillingSide,
    setSide: (side: string) => void setTab(side === "you" ? "you" : null),
    // `?tab=automation-credits` links land on the charges.
    opensAtCharges: tab === "automation-credits",
  };
}
