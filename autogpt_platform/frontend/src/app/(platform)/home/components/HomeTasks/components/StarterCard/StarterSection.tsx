import { useState } from "react";
import type { HomeTaskStarterView, HomeTaskStarters } from "../../types";
import { StarterCard } from "./StarterCard";
import { StarterList } from "./StarterList";

interface Props {
  starters: HomeTaskStarters;
  /** The starter on its way to a chat now. */
  startingId?: string | null;
  canStart?: boolean;
  onStart: (starter: HomeTaskStarterView) => void;
}

/** First visit: one starter in the card, the others as a list under it.
 *  A pick takes the row it was picked from out of the list, so focus goes
 *  to the picked starter's heading in the card. */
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
    <div className="mb-4">
      <div className="rounded-3xl shadow-lift">
        <StarterCard
          key={lead.id}
          starter={lead}
          autoFocus={pickedId === lead.id ? "always" : null}
          isStarting={startingId === lead.id}
          canStart={canStart && !startingId}
          onStart={onStart}
        />
      </div>
      <StarterList
        starters={list.filter((item) => item.id !== lead.id)}
        onPick={(starter) => setPickedId(starter.id)}
      />
    </div>
  );
}
