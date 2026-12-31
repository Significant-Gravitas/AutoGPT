import { getTeamInitial } from "@/components/atoms/TeamTile/helpers";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { Text } from "@/components/atoms/Text/Text";
import type { ChatPlace } from "../chatPlace";

interface Props {
  place: ChatPlace;
}

/** The place's square, at the size of a line of small text. */
export function PlaceTile({ place: { name, team } }: Props) {
  if (team) {
    return (
      <TeamTile
        teamId={team.id}
        name={name}
        isDefault={team.isDefault}
        size="row"
      />
    );
  }
  return (
    <span
      aria-hidden
      className="inline-flex size-4.5 shrink-0 items-center justify-center rounded bg-surface-inverse max-md:size-5"
    >
      <Text as="span" variant="tiny" weight="semibold" tone="inverse">
        {getTeamInitial(name)}
      </Text>
    </span>
  );
}
