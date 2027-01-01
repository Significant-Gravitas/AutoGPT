import { PlusSignIcon } from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

import { isLongTeamName } from "../../helpers";

interface Props {
  query: string;
  canMakeTeams: boolean;
  // Who to ask, when the reader can't make a team.
  whoCanStart: string;
  onNewTeam: (name: string) => void;
  onClear: () => void;
}

function asTeamName(query: string) {
  const [initial] = query;
  const capital = initial.toUpperCase();
  // "ß" would become "SS", and the longest name too long.
  return capital.length === initial.length
    ? `${capital}${query.slice(initial.length)}`
    : query;
}

/** In place of the groups, when the search finds no team. */
export function NoTeamMatches({
  query,
  canMakeTeams,
  whoCanStart,
  onNewTeam,
  onClear,
}: Props) {
  const name = asTeamName(query);
  const askFor = whoCanStart
    ? ` ${whoCanStart} can tell you, and can start one.`
    : "";

  return (
    <section className="flex flex-col items-start gap-3 rounded-lg border border-separator bg-surface p-5">
      <div className="flex min-w-0 flex-col gap-1">
        <Text
          variant="body"
          weight="medium"
          as="h2"
          className="[overflow-wrap:anywhere]"
        >{`No team matches “${query}”`}</Text>
        <Text variant="small" tone="secondary">
          {canMakeTeams
            ? "It doesn't exist yet."
            : `It may be private, or not exist yet.${askFor}`}
        </Text>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        {canMakeTeams ? (
          <Button
            size="small"
            leadingIcon={PlusSignIcon}
            onClick={() => onNewTeam(name)}
          >
            {isLongTeamName(name) ? "New team" : `New team “${name}”`}
          </Button>
        ) : null}
        <Button
          variant={canMakeTeams ? "ghost" : "secondary"}
          size="small"
          onClick={onClear}
        >
          Show all teams
        </Button>
      </div>
    </section>
  );
}
