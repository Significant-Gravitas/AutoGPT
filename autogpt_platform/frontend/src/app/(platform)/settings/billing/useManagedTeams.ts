import type { OrgSpend } from "@/app/api/__generated__/models/orgSpend";

import {
  managedTeams,
  wholeTeams,
} from "./components/OrgBilling/components/SpendCard/spend-scope";
import { useOrgTeams } from "./useOrgTeams";
import type { useSpendPart } from "./useSpendPart";

type Spend = Pick<
  ReturnType<typeof useSpendPart>,
  "seesTeams" | "ever" | "isScopeKnown"
>;

// The teams the viewer manages, by the server's word: a team's own billing
// manager sees its spend too.
export function useManagedTeams({ seesTeams, ever, isScopeKnown }: Spend) {
  const { teams, isAnswered } = useOrgTeams();

  // Null for someone who manages none, or whose teams can't be named: a team's
  // own billing manager is known by its spend alone, and there never was any.
  // Empty while the spend of all days can't be read: one of their teams may be
  // missing then, so none is named and nothing left out.
  function whichTeams(spendOfAllDays: OrgSpend | undefined) {
    if (!spendOfAllDays) return [];
    const managed = managedTeams(teams, wholeTeams(spendOfAllDays));
    return managed.length > 0 ? managed : null;
  }

  return {
    managedTeams: seesTeams ? whichTeams(ever) : null,
    // Until then a tab's name and the closing line could still change.
    isManagingKnown: isScopeKnown && (!seesTeams || isAnswered),
  };
}
