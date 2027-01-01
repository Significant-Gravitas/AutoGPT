import { formatCents } from "@/lib/money";

import { DaysButton } from "./components/DaysButton";
import { NothingUsedCard, SpendFrame } from "./components/SpendFrame";
import { SpendRow } from "./components/SpendRow";
import { PlaceTile } from "./components/Tiles";
import { teamKey } from "./spend-scope";
import { placeName, placeNote } from "./spend-words";
import type { useWorkCard } from "./useWorkCard";

interface Props {
  card: ReturnType<typeof useWorkCard>;
  orgName: string;
  hasPlans: boolean;
}

// The viewer's own use, by team.
export function WorkCard({ card, orgName, hasPlans }: Props) {
  const { spendDays, describeTeam, usage, rows } = card;
  const cents = usage.cents ?? 0;
  const { days } = spendDays;
  const whoPays = hasPlans ? ` ${orgName} pays, not you.` : "";

  if (usage.isNeverUsed)
    return (
      <NothingUsedCard
        title="You haven't used any credits yet"
        message={`When a workflow you start runs, what it used shows here, by team.${hasPlans ? ` ${orgName} pays for it, not you. Chats use your allowance instead.` : ""}`}
      />
    );

  return (
    <SpendFrame
      title="What your work used"
      errorContext="what your work used"
      line={
        usage.isLoading || usage.cents === null
          ? null
          : `${formatCents(cents)} ${days.when}.${whoPays}`
      }
      daysButton={<DaysButton orgName={orgName} spendDays={spendDays} />}
      isError={usage.isError}
      onRetry={usage.retry}
      message={
        usage.isEmpty ? `No workflow runs or paid tools ${days.within}.` : null
      }
    >
      {rows.map(({ team, total_spent: used }) => {
        const { isGeneral, isPrivate } = describeTeam(team);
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
