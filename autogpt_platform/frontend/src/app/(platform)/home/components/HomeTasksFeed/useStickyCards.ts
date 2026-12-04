import { useState } from "react";
import type { HomeTaskCard } from "@/app/api/__generated__/models/homeTaskCard";

export interface FeedCard {
  card: HomeTaskCard;
  /** Gone from the feed without an answer from this page. */
  answeredElsewhere: boolean;
}

/** Home never drops a card it has shown without saying why. A card that
 *  leaves the feed after an answer here just goes; one that leaves without
 *  one was answered somewhere else and says so; a result marked seen here
 *  stays on screen until the person moves on. */
export function useStickyCards(feedCards: HomeTaskCard[] | undefined) {
  const [known, setKnown] = useState(() => byId(feedCards));
  const [lastFeed, setLastFeed] = useState(feedCards);
  const [answeredHere, setAnsweredHere] = useState<string[]>([]);
  const [seenHere, setSeenHere] = useState<string[]>([]);

  // Every card a feed has carried, kept from the render the feed arrives in.
  if (feedCards !== lastFeed) {
    setLastFeed(feedCards);
    setKnown((prev) => ({ ...prev, ...byId(feedCards) }));
  }

  const live = new Set((feedCards ?? []).map((card) => card.id));
  const gone = Object.values(known).filter(
    (card) => !live.has(card.id) && !answeredHere.includes(card.id),
  );
  const cards: FeedCard[] = [
    ...(feedCards ?? []).map((card) => ({ card, answeredElsewhere: false })),
    ...gone.map((card) => ({
      card,
      answeredElsewhere: !(
        card.kind === "result" && seenHere.includes(card.id)
      ),
    })),
  ];

  return {
    cards,
    markAnsweredHere(id: string) {
      setAnsweredHere((prev) => (prev.includes(id) ? prev : [...prev, id]));
    },
    markSeenHere(id: string) {
      setSeenHere((prev) => (prev.includes(id) ? prev : [...prev, id]));
    },
    wasSeenHere: (id: string) => seenHere.includes(id),
  };
}

function byId(cards: HomeTaskCard[] | undefined): Record<string, HomeTaskCard> {
  return Object.fromEntries((cards ?? []).map((card) => [card.id, card]));
}
