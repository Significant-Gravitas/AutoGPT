import { useState } from "react";

import { useSpendDays } from "../../../useSpendDays";
import type { ManagedTeam } from "../helpers";
import { ChargesCard } from "./ChargesCard/ChargesCard";
import { scopeHeading, type ChargesScope } from "./ChargesCard/charges-scope";
import { SpendCard } from "./SpendCard/SpendCard";
import { useSpendCard } from "./SpendCard/useSpendCard";

interface Props {
  orgName: string;
  // Of someone who doesn't see the whole organization's. Empty when it can't be
  // told which: then the charges are as the server sends them.
  teams?: ManagedTeam[];
  scrollsIntoView: boolean;
}

// Where the credits went, and the charges behind it: of the same days, and of
// the team or the person picked above.
export function SpendAndCharges({ orgName, teams, scrollsIntoView }: Props) {
  const spendDays = useSpendDays(orgName);
  const card = useSpendCard({ orgName, spendDays });
  const [picked, setPicked] = useState<ChargesScope | null>(null);

  const onlyTeam =
    teams?.length === 1 ? { team: teams[0], person: null } : null;
  const severalTeams = teams && teams.length > 1 ? teams : undefined;
  const scope = picked ?? onlyTeam;
  const heading = scope
    ? scopeHeading(scope)
    : teams
      ? "Charges in your teams"
      : "Latest charges";

  return (
    <>
      <SpendCard
        card={card}
        orgName={orgName}
        managedTeams={severalTeams}
        onShowCharges={setPicked}
      />
      <ChargesCard
        key={heading}
        heading={heading}
        scope={scope}
        // Without a day to pick there is nothing to narrow: credits added long
        // ago still show.
        days={card.isNeverUsed ? null : spendDays.days}
        teams={severalTeams}
        scrollsIntoView={scrollsIntoView}
        onShowAll={picked ? () => setPicked(null) : undefined}
        onShowEarlier={spendDays.showEarlier}
      />
    </>
  );
}
