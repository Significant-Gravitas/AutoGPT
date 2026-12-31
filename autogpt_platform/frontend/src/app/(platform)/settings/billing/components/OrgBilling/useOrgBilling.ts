import { startOfMonth } from "date-fns";
import { parseAsString, useQueryState } from "nuqs";

import { useNowMinute } from "@/hooks/useNowMinute";

import { useOrgPeople } from "../../useOrgPeople";
import { useOrgPlan } from "../../useOrgPlan";
import { useOrgSpend } from "../../useOrgSpend";
import { useOrgTeams } from "../../useOrgTeams";
import { firstName } from "../PlanContact/message";
import { managedTeams, wholeTeams } from "./components/SpendCard/spend-scope";
import type { BillingSide } from "./helpers";

export function useOrgBilling() {
  const { plan, orgName, updatedAt, isLoading, retry } = useOrgPlan();
  const people = useOrgPeople();
  const { teams } = useOrgTeams();
  const month = useOrgSpend({ from: startOfMonth(useNowMinute()) });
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
      month.data?.view === "teams"
        ? managedTeams(teams, wholeTeams(month.data))
        : null,
    // Answered once, if only with an error: a card that then asks again must not
    // send the page back to its loading state, which would take the card away.
    isManagingKnown: month.isFetched,
    side: (tab === "you" ? "you" : "org") as BillingSide,
    setSide: (side: string) => void setTab(side === "you" ? "you" : null),
    // `?tab=automation-credits` links land on the charges.
    opensAtCharges: tab === "automation-credits",
  };
}
