import type { OrgSpend } from "@/app/api/__generated__/models/orgSpend";

import { formatCents } from "../../../../helpers";
import { useOrgTeams } from "../../../../useOrgTeams";
import { useSpendDays } from "../../../../useSpendDays";
import { useSpendOfDays } from "../../../../useSpendOfDays";
import { DaysButton } from "./components/DaysButton";
import { NothingUsedCard, SpendFrame } from "./components/SpendFrame";
import { SpendRow } from "./components/SpendRow";
import { PlaceTile } from "./components/Tiles";
import { teamKey, teamsOf } from "./spend-scope";
import { placeName, placeNote } from "./spend-words";

interface Props {
  orgName: string;
}

// The viewer's own use, by team.
export function WorkCard({ orgName }: Props) {
  const spendDays = useSpendDays(orgName);
  const { describeTeam, retryTeams } = useOrgTeams();
  const usage = useSpendOfDays({
    spendDays,
    rowsOf: yourTeams,
  });
  const rows = usage.spend ? yourTeams(usage.spend) : [];
  const cents = usage.cents ?? 0;
  const { days } = spendDays;

  if (usage.isNeverUsed)
    return (
      <NothingUsedCard
        title="You haven't used any credits yet"
        message={`When a workflow you start runs, what it used shows here, by team. ${orgName} pays for it, not you. Chats use your allowance instead.`}
      />
    );

  return (
    <SpendFrame
      title="What your work used"
      line={
        usage.isLoading || usage.cents === null
          ? null
          : `${formatCents(cents)} ${days.when}. ${orgName} pays, not you.`
      }
      daysButton={<DaysButton orgName={orgName} spendDays={spendDays} />}
      isError={usage.isError}
      onRetry={usage.retry}
      onRetryTeams={retryTeams}
      message={
        usage.isEmpty
          ? `No workflow runs or paid tools from ${days.label}.`
          : null
      }
    >
      {rows.map(({ team, total_spent: used }) => {
        const { isGeneral, isPrivate } = describeTeam(team.team_id);
        return (
          <SpendRow
            key={teamKey(team)}
            tile={
              <PlaceTile team={team} orgName={orgName} isGeneral={isGeneral} />
            }
            name={placeName(team, orgName)}
            note={placeNote(team, isGeneral)}
            isPrivate={isPrivate}
            cents={used}
            totalCents={cents}
          />
        );
      })}
    </SpendFrame>
  );
}

function yourTeams(spend: OrgSpend) {
  return teamsOf(spend.teams, (person) => person.is_you);
}
