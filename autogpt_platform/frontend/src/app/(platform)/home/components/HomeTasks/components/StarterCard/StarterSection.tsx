import { useState } from "react";
import type { HomeTaskStarterView, HomeTaskStarters } from "../../types";
import { nextStarter } from "./helpers";
import { StarterCard } from "./StarterCard";
import { StarterList } from "./StarterList";

interface Props {
  starters: HomeTaskStarters;
  /** The starter on its way to a chat now. */
  startingId?: string | null;
  canStart?: boolean;
  onStart: (starter: HomeTaskStarterView) => void;
}

/** First visit: one starter in the card, the width of Home, and the others
 *  as a list under "Or start with". Picking one from the list, or "Show me
 *  another", puts it in the card and takes it out of the list, so focus
 *  goes to its ask in the card. */
export function StarterSection({
  starters,
  startingId = null,
  canStart = true,
  onStart,
}: Props) {
  const [pickedId, setPickedId] = useState<string | null>(null);
  const list = starters.starters;
  const lead = list.find((item) => item.id === pickedId) ?? list[0];
  if (!lead) return null;
  return (
    <div>
      <StarterCard
        key={lead.id}
        starter={lead}
        autoFocus={pickedId === lead.id ? "always" : null}
        isStarting={startingId === lead.id}
        canStart={canStart && !startingId}
        onStart={onStart}
        onAnother={
          list.length > 1
            ? () => setPickedId(nextStarter(list, lead).id)
            : undefined
        }
      />
      <StarterList
        starters={list.filter((item) => item.id !== lead.id)}
        onPick={(starter) => setPickedId(starter.id)}
      />
    </div>
  );
}
