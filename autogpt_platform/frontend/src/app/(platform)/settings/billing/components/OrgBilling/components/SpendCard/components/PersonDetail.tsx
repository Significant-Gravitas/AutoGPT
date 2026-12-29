import type { PersonSpend } from "@/app/api/__generated__/models/personSpend";
import type { TeamSpend } from "@/app/api/__generated__/models/teamSpend";
import { Text } from "@/components/atoms/Text/Text";

import { formatCents } from "../../../../../helpers";
import { plural } from "../../../../../org-dates";
import type { useOrgTeams } from "../../../../../useOrgTeams";
import { personName, placeName, placeNote } from "../spend-words";
import { sumOf, teamKey, teamsOf } from "../spend-scope";
import { PanelHeading } from "./PanelHeading";
import { PanelRow } from "./PanelRow";
import { PersonFace, PlaceTile } from "./Tiles";

interface HeadingProps {
  person: PersonSpend;
  teams: TeamSpend[];
  when: string;
  // The teams of a reader who sees only those, and so can't say in how many
  // the person works.
  managedNames: string[] | null;
}

export function PersonHeading({
  person,
  teams,
  when,
  managedNames,
}: HeadingProps) {
  const theirs = teamsOf(teams, ({ user_id }) => user_id === person.user_id);
  const teamCount = theirs.filter(({ team }) => team.team_id).length;
  const inTeams = teamCount > 0 ? `, in ${plural(teamCount, "team")}` : "";
  const where = managedNames
    ? ` in ${managedNames.length === 1 ? managedNames[0] : "your teams"}`
    : inTeams;
  return (
    <PanelHeading
      tile={<PersonFace person={person} size="large" />}
      name={personName(person)}
      lines={[`${formatCents(sumOf(theirs))} ${when}${where}`]}
    />
  );
}

interface Props {
  person: PersonSpend;
  teams: TeamSpend[];
  orgName: string;
  describeTeam: ReturnType<typeof useOrgTeams>["describeTeam"];
}

export function PersonDetail({ person, teams, orgName, describeTeam }: Props) {
  const theirs = teamsOf(teams, ({ user_id }) => user_id === person.user_id);
  return (
    <>
      <Text variant="small" tone="muted" as="h3" className="mt-5">
        Teams
      </Text>
      <ul className="flex flex-col divide-y divide-separator">
        {theirs.map(({ team, total_spent: cents }) => {
          const { isGeneral, isPrivate } = describeTeam(team.team_id);
          return (
            <PanelRow
              key={teamKey(team)}
              tile={
                <PlaceTile
                  team={team}
                  orgName={orgName}
                  isGeneral={isGeneral}
                />
              }
              name={placeName(team, orgName)}
              note={placeNote(team, isGeneral)}
              isPrivate={isPrivate}
              cents={cents}
              totalCents={sumOf(theirs)}
            />
          );
        })}
      </ul>
    </>
  );
}
