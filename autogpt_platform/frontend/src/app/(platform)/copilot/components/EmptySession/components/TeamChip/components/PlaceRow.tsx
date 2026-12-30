import { TeamChoice } from "@/components/molecules/TeamRow/TeamChoice";
import { NamedRow, TeamRow } from "@/components/molecules/TeamRow/TeamRow";
import type { ChatPlace } from "../../../chatPlace";
import { getPlaceDetail } from "../helpers";
import { PlaceTile } from "./PlaceTile";

interface Props {
  place: ChatPlace;
  organizationName: string;
  isSelected: boolean;
  isTabStop: boolean;
  isDrawer: boolean;
  onSelect: (teamID: string | null) => void;
}

export function PlaceRow({
  place,
  organizationName,
  isSelected,
  isTabStop,
  isDrawer,
  onSelect,
}: Props) {
  const detail = getPlaceDetail(place, organizationName);
  return (
    <TeamChoice
      isSelected={isSelected}
      isDrawer={isDrawer}
      tabIndex={isTabStop ? 0 : -1}
      data-place-option
      onSelect={() => onSelect(place.teamID)}
    >
      {place.team ? (
        <TeamRow team={place.team} detail={detail} />
      ) : (
        <NamedRow
          mark={<PlaceTile place={place} />}
          name={place.name}
          detail={detail}
        />
      )}
    </TeamChoice>
  );
}
