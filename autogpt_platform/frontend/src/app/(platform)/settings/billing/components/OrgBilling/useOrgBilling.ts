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
  const { teams } = useOrgTeams();
  const spend = useSpendPart({ plan, isPlanLoading: isLoading });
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
    // The server's word: a team's own billing manager sees its spend too. Null
    // for someone who manages none.
    managedTeams:
      spend.month?.view === "teams"
        ? managedTeams(teams, wholeTeams(spend.month))
        : null,
    spend,
    side: (tab === "you" ? "you" : "org") as BillingSide,
    setSide: (side: string) => void setTab(side === "you" ? "you" : null),
    // `?tab=automation-credits` links land on the charges.
    opensAtCharges: tab === "automation-credits",
  };
}
