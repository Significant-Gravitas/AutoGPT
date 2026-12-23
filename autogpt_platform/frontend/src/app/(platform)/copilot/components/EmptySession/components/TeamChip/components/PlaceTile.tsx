import { getTeamInitial } from "@/components/atoms/TeamTile/helpers";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { Text } from "@/components/atoms/Text/Text";
import type { ChatPlace } from "../../../chatPlace";

interface Props {
  place: ChatPlace;
}

export function PlaceTile({ place }: Props) {
  if (place.teamID !== null) {
    return (
      <TeamTile
        teamId={place.teamID}
        name={place.name}
        isDefault={place.kind === "general"}
      />
    );
  }
  return (
    <span
      aria-hidden
      className="inline-flex size-6 shrink-0 items-center justify-center rounded-md bg-surface-inverse"
    >
      <Text as="span" variant="small" weight="semibold" tone="inverse">
        {getTeamInitial(place.name)}
      </Text>
    </span>
  );
}
