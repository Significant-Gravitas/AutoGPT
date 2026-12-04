import { useState } from "react";
import type { HomeTaskStarterView, HomeTaskStarters } from "../../types";
import { StarterCard } from "./StarterCard";
import { StarterList } from "./StarterList";

interface Props {
  starters: HomeTaskStarters;
  onStart: (starter: HomeTaskStarterView) => void;
}

/** First visit: one starter in the card, the others as a list under it. */
export function StarterSection({ starters, onStart }: Props) {
  const [pickedId, setPickedId] = useState<string | null>(null);
  const list = starters.starters;
  const lead = list.find((item) => item.id === pickedId) ?? list[0];
  if (!lead) return null;
  return (
    <div className="mb-4">
      <div className="rounded-3xl shadow-lift">
        <StarterCard starter={lead} onStart={onStart} />
      </div>
      <StarterList
        starters={list.filter((item) => item.id !== lead.id)}
        onPick={(starter) => setPickedId(starter.id)}
      />
    </div>
  );
}
