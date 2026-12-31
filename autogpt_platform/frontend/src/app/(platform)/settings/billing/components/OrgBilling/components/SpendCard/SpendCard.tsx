import type { PersonSpend } from "@/app/api/__generated__/models/personSpend";
import type { TeamSpend } from "@/app/api/__generated__/models/teamSpend";

import { SPEND_CARD_ID, type ManagedTeam } from "../../helpers";
import type { ChargesScope } from "../ChargesCard/charges-scope";
import { DaysButton } from "./components/DaysButton";
import { NothingUsedCard, SpendFrame, TotalRow } from "./components/SpendFrame";
import { SpendPanel } from "./components/SpendPanel";
import { SpendRow } from "./components/SpendRow";
import { PersonFace, PlaceTile } from "./components/Tiles";
import { personKey, teamKey } from "./spend-scope";
import { peopleCount, personName, placeName, placeNote } from "./spend-words";
import type { useSpendCard } from "./useSpendCard";

interface Props {
  card: ReturnType<typeof useSpendCard>;
  orgName: string;
  // Of someone who manages several, for the charges behind it.
  managedTeams?: ManagedTeam[];
  onShowCharges: (scope: ChargesScope) => void;
}

// Where the credits went: by team, or, for someone who manages one team, by
// person.
export function SpendCard({
  card,
  orgName,
  managedTeams,
  onShowCharges,
}: Props) {
  const { teams, cents, managedNames, describeTeam } = card;
  const onlyTeam =
    card.seesEveryTeam === false &&
    managedNames.length === 1 &&
    teams.length <= 1
      ? managedNames[0]
      : null;
  const title = onlyTeam
    ? `Where ${onlyTeam}'s credits went`
    : card.seesEveryTeam === false
      ? "Where your teams' credits went"
      : "Where the credits went";

  if (card.isNeverUsed)
    return (
      <NothingUsedCard
        id={SPEND_CARD_ID}
        title={title}
        message={`When a workflow runs in ${orgName}, what it used shows here, by team and person.`}
      />
    );

  return (
    <>
      <SpendFrame
        id={SPEND_CARD_ID}
        title={title}
        errorContext="where the credits went"
        line={card.line}
        daysButton={<DaysButton orgName={orgName} spendDays={card.spendDays} />}
        isError={card.isError}
        onRetry={card.retry}
        message={
          card.isEmpty
            ? `No workflow runs or paid tools ${card.spendDays.days.within}.`
            : null
        }
      >
        {onlyTeam
          ? teams.flatMap((team) =>
              team.people.map((person) => (
                <PersonRow
                  key={personKey(person)}
                  person={person}
                  totalCents={cents}
                  onOpen={() =>
                    card.open({
                      team: teamKey(team),
                      person: personKey(person),
                    })
                  }
                />
              )),
            )
          : teams.map((team) => (
              <TeamRow
                key={teamKey(team)}
                team={team}
                orgName={orgName}
                totalCents={cents}
                {...describeTeam(team)}
                onOpen={() => card.open({ team: teamKey(team), person: null })}
              />
            ))}
        <TotalRow
          label={
            onlyTeam ?? (card.seesEveryTeam === false ? "Your teams" : "Total")
          }
          cents={cents}
        />
      </SpendFrame>
      <SpendPanel
        card={card}
        orgName={orgName}
        startsWithPerson={onlyTeam !== null}
        teams={managedTeams}
        onShowCharges={onShowCharges}
      />
    </>
  );
}

interface TeamRowProps {
  team: TeamSpend;
  orgName: string;
  totalCents: number;
  isGeneral: boolean;
  isPrivate: boolean;
  onOpen: () => void;
}

function TeamRow({
  team,
  orgName,
  totalCents,
  isGeneral,
  isPrivate,
  onOpen,
}: TeamRowProps) {
  const isDeleted = team.team_id !== null && !team.team_name;
  return (
    <SpendRow
      tile={<PlaceTile team={team} orgName={orgName} isGeneral={isGeneral} />}
      name={placeName(team, orgName)}
      note={placeNote(team, isGeneral)}
      isPrivate={isPrivate}
      detail={peopleCount(team.people.filter((one) => one.user_id).length)}
      cents={team.total_spent}
      totalCents={totalCents}
      isInOpeningList
      onOpen={isDeleted ? undefined : onOpen}
    />
  );
}

function PersonRow({
  person,
  totalCents,
  onOpen,
}: {
  person: PersonSpend;
  totalCents: number;
  onOpen: () => void;
}) {
  return (
    <SpendRow
      tile={<PersonFace person={person} />}
      name={personName(person)}
      cents={person.total_spent}
      totalCents={totalCents}
      isInOpeningList
      onOpen={person.name ? onOpen : undefined}
    />
  );
}
