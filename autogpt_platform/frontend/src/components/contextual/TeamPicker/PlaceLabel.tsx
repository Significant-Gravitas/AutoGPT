import { SlottedText } from "@/components/atoms/SlottedText/SlottedText";
import { PlaceTile } from "./PlaceTile";
import { ACTION_WORDS, type TeamAction } from "./teamActions";
import type { WorkPlace } from "./workPlace";

interface Props {
  action: TeamAction;
  place: WorkPlace;
}

/** What a dark button says: its verb, and the place with its square. */
export function PlaceLabel({ action, place }: Props) {
  return (
    <span className="flex min-w-0 items-center whitespace-pre">
      <SlottedText
        template={ACTION_WORDS[action].inPlace}
        slots={{
          place: (
            <span className="ml-1 flex min-w-0 items-center gap-2">
              <PlaceTile place={place} isOnDark />
              <bdi className="min-w-0 truncate">{place.name}</bdi>
            </span>
          ),
        }}
      />
    </span>
  );
}
