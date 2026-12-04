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

/** First visit: one starter in the card, the others as a list under it. */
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
          starter={lead}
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
