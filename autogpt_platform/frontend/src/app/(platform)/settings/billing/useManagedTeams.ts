import { useState } from "react";

import type { Managing } from "./components/OrgBilling/helpers";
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
// manager is known by its spend alone, so they can be named only once the spend
// of all days was read.
export function useManagedTeams({
  seesTeams,
  ever,
  isScopeKnown,
}: Spend): Managing {
  const { teams, isAnswered } = useOrgTeams();

  // Until the teams are known, a tab's name and the closing line could still change. Known
  // once, it stays known, also when a month that failed answers after all and
  // only then says that there are teams: the cards mustn't give way to waiting.
  const [wasKnown, setWasKnown] = useState(false);
  const isKnown = isScopeKnown && (!seesTeams || isAnswered);
  if (isKnown && !wasKnown) setWasKnown(true);

  if (!isKnown && !wasKnown) return { state: "loading" };
  if (!seesTeams) return { state: "none" };
  if (!ever) return { state: "unnamed" };
  const managed = managedTeams(teams, wholeTeams(ever));
  return managed.length > 0
    ? { state: "named", teams: managed }
    : { state: "none" };
}
