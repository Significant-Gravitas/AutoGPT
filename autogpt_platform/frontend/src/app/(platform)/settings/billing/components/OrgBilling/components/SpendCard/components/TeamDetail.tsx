import { ArrowDown01Icon } from "@hugeicons/core-free-icons";
import { useState } from "react";

import type { PersonSpend } from "@/app/api/__generated__/models/personSpend";
import type { TeamSpend } from "@/app/api/__generated__/models/teamSpend";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { formatUsagePercent } from "@/services/usageExperience/helpers";

import { formatCents } from "../../../../../helpers";
import { personName, placeName, placeNote } from "../spend-words";
import { personKey } from "../spend-scope";
import { PanelHeading } from "./PanelHeading";
import { PanelRow } from "./PanelRow";
import { PersonFace, PlaceTile } from "./Tiles";

const PEOPLE_SHOWN = 8;

interface HeadingProps {
  team: TeamSpend;
  orgName: string;
  isGeneral: boolean;
  isPrivate: boolean;
  when: string;
  // What the team's share is of, for those who see it all.
  whole: { cents: number; of: string } | null;
}

export function TeamHeading({
  team,
  orgName,
  isGeneral,
  isPrivate,
  when,
  whole,
}: HeadingProps) {
  const spent = `${formatCents(team.total_spent)} ${when}`;
  const share =
    whole && whole.cents > 0
      ? ` · ${formatUsagePercent((team.total_spent / whole.cents) * 100)} of ${whole.of}`
      : "";
  return (
    <PanelHeading
      tile={
        <PlaceTile
          team={team}
          orgName={orgName}
          isGeneral={isGeneral}
          size="large"
        />
      }
      name={placeName(team, orgName)}
      note={placeNote(team, isGeneral)}
      isPrivate={isPrivate}
      lines={[
        `${spent}${share}`,
        ...(team.team_id
          ? []
          : [`Work that belongs to all of ${orgName}, not to one team.`]),
      ]}
    />
  );
}

interface Props {
  team: TeamSpend;
  onOpenPerson: (person: PersonSpend) => void;
}

export function TeamDetail({ team, onOpenPerson }: Props) {
  const [showsAll, setShowsAll] = useState(false);
  const people = showsAll ? team.people : team.people.slice(0, PEOPLE_SHOWN);
  return (
    <>
      <Text variant="small" tone="muted" as="h3" className="mt-5">
        People
      </Text>
      <ul className="flex flex-col divide-y divide-separator">
        {people.map((person) => (
          <PanelRow
            key={personKey(person)}
            tile={<PersonFace person={person} />}
            name={personName(person)}
            cents={person.total_spent}
            totalCents={team.total_spent}
            onOpen={person.name ? () => onOpenPerson(person) : undefined}
            isInOpeningList
          />
        ))}
      </ul>
      {people.length < team.people.length ? (
        <div className="border-t border-separator pt-1.5">
          <Button
            variant="ghost"
            size="small"
            rightIcon={<Icon icon={ArrowDown01Icon} size={16} />}
            onClick={() => setShowsAll(true)}
          >
            Show all {team.people.length}
          </Button>
        </div>
      ) : null}
    </>
  );
}
