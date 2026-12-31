import { useState } from "react";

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

  // Until it is, a tab's name and the closing line could still change. Known
  // once, it stays known, also when a month that failed answers after all and
  // only then says that there are teams: the cards mustn't give way to waiting.
  const [wasKnown, setWasKnown] = useState(false);
  const isKnown = isScopeKnown && (!seesTeams || isAnswered);
  if (isKnown && !wasKnown) setWasKnown(true);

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
    isManagingKnown: isKnown || wasKnown,
  };
}
