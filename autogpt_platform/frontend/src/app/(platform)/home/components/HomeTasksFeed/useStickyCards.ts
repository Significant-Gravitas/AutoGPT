import { useState } from "react";
import type { HomeTaskCard } from "@/app/api/__generated__/models/homeTaskCard";
import { viewIdOf } from "./helpers";

export interface FeedCard {
  card: HomeTaskCard;
  /** Gone from the feed without an answer from this page. */
  answeredElsewhere: boolean;
}

/** Home never drops a card it has shown without saying why. Each ask is
 *  kept under its id on the page, so a new ask from the same task is a new
 *  card, and the ask it replaced was answered somewhere else. A card that
 *  leaves the feed while its answer from here is on its way, or after it
 *  landed, stays as it was: the cards' own answered state takes it away,
 *  in the same step that says what happened. A result marked seen here
 *  stays on screen until the person moves on; one that leaves unseen here
 *  was seen somewhere else, and leaves quietly, as nothing was asked. So
 *  does any other card of a task the person answered here this visit: its
 *  Expert is carrying on with that answer, and a card that came and went
 *  meanwhile asked for nothing new. */
export function useStickyCards(feedCards: HomeTaskCard[] | undefined) {
  const [known, setKnown] = useState(() => byViewId(feedCards));
  const [lastFeed, setLastFeed] = useState(feedCards);
  const [answeredHere, setAnsweredHere] = useState<string[]>([]);
  const [answeredTasks, setAnsweredTasks] = useState<string[]>([]);
  const [sending, setSending] = useState<string[]>([]);
  const [seenHere, setSeenHere] = useState<string[]>([]);
  const [skippedHere, setSkippedHere] = useState<string[]>([]);

  // Every card a feed has carried, kept from the render the feed arrives in.
  if (feedCards !== lastFeed) {
    setLastFeed(feedCards);
    setKnown((prev) => ({ ...prev, ...byViewId(feedCards) }));
  }

  const live = new Set((feedCards ?? []).map(viewIdOf));
  const gone = Object.entries(known).filter(([id]) => !live.has(id));
  const isHandledHere = (id: string) =>
    answeredHere.includes(id) || sending.includes(id);
  const isKept = (id: string, card: HomeTaskCard) =>
    isHandledHere(id) ||
    (card.kind === "result"
      ? seenHere.includes(id)
      : !answeredTasks.includes(card.task.id));
  const cards: FeedCard[] = [
    ...(feedCards ?? []).map((card) => ({ card, answeredElsewhere: false })),
    ...gone
      .filter(([id, card]) => isKept(id, card))
      .map(([id, card]) => ({
        card,
        answeredElsewhere: card.kind !== "result" && !isHandledHere(id),
      })),
  ];

  return {
    cards,
    /** An answer from this page is on its way (or no longer is). */
    markSending(id: string, isSending: boolean) {
      setSending((prev) => toggle(prev, id, isSending));
    },
    markAnsweredHere(id: string) {
      setAnsweredHere((prev) => toggle(prev, id, true));
      setSending((prev) => toggle(prev, id, false));
    },
    /** An answer from this page landed for this task. */
    markTaskAnswered(taskId: string) {
      setAnsweredTasks((prev) => toggle(prev, taskId, true));
    },
    markSeenHere(id: string) {
      setSeenHere((prev) => toggle(prev, id, true));
    },
    wasSeenHere: (id: string) => seenHere.includes(id),
    seenHere,
    markSkippedHere(id: string) {
      setSkippedHere((prev) => toggle(prev, id, true));
    },
    skippedHere,
  };
}

function byViewId(
  cards: HomeTaskCard[] | undefined,
): Record<string, HomeTaskCard> {
  return Object.fromEntries(
    (cards ?? []).map((card) => [viewIdOf(card), card]),
  );
}

function toggle(list: string[], id: string, on: boolean) {
  if (on) return list.includes(id) ? list : [...list, id];
  return list.includes(id) ? list.filter((item) => item !== id) : list;
}
