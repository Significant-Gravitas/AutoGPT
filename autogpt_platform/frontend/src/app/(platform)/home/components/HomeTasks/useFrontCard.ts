import { useState } from "react";
import { needsAnswer } from "./helpers";
import type { HomeTaskCardView } from "./types";
import type { AutoFocus } from "./useFocusOnMount";

/** Focus goes to the heading once no card is left to land on. */
export const FOCUS_HEADING = "heading";

export interface Front {
  /** The card in front. Pinned once shown, so a feed read that ranks
   *  another card first never swaps it under the person, with one
   *  exception: a card that needs an answer takes the front from a result
   *  when it arrives (see useFrontCard). */
  id: string | null;
  /** Where focus goes next: a card's id, or the heading. */
  focus: { id: string; mode: AutoFocus } | null;
}

interface Options {
  isSkipped: (card: HomeTaskCardView) => boolean;
  /** An answer from this card is on its way. */
  isBusy: (id: string) => boolean;
}

/** Which open card is in front, and where focus goes next. A card that
 *  needs an answer and was not open at the last render has arrived: it
 *  takes the front from a result, or when nothing is pinned, unless an
 *  answer from the card in front is on its way. Behind an ask the person
 *  is on, it waits as a step. The first render counts nothing as arrived,
 *  and a skipped card never arrives, so a reload or an unskip moves
 *  nothing. */
export function useFrontCard(
  cards: HomeTaskCardView[],
  open: HomeTaskCardView[],
  answered: Record<string, string>,
  show: (text: string) => void,
  { isSkipped, isBusy }: Options,
) {
  const [front, setFront] = useState<Front>({ id: null, focus: null });
  const [shownId, setShownId] = useState<string | null>(null);
  const [askIds, setAskIds] = useState<string[] | null>(null);
  const asks = open.filter(needsAnswer).map((card) => card.id);
  const pinned = open.find((card) => card.id === front.id) ?? null;
  const arrived = askIds
    ? (open.find(
        (card) =>
          needsAnswer(card) && !isSkipped(card) && !askIds.includes(card.id),
      ) ?? null)
    : null;
  const takesFront =
    arrived !== null &&
    (!pinned || (!needsAnswer(pinned) && !isBusy(pinned.id)));
  const current = takesFront ? arrived : (pinned ?? open[0] ?? null);

  // The asks open now, kept for the next render to tell what arrived. An
  // arrival that takes the front is pinned in the same step; focus that
  // was inside the result it replaced (and went with it) lands on it.
  if (!askIds || !sameIds(askIds, asks)) {
    setAskIds(asks);
    if (takesFront && arrived) {
      setFront((prev) => ({
        id: arrived.id,
        focus: pinned ? { id: arrived.id, mode: "if-lost" } : prev.focus,
      }));
    }
  }

  // Another card came to the front without the person moving: pin it. If
  // the one before it went because it was answered somewhere else, say so,
  // as an answer here would, and give focus that fell with it to the card
  // that took its place.
  if ((current?.id ?? null) !== shownId) {
    setShownId(current?.id ?? null);
    const left = cards.find((card) => card.id === shownId);
    const leftElsewhere = Boolean(left?.answered && !answered[left.id]);
    if (left?.answered && leftElsewhere) show(left.answered);
    if (leftElsewhere || (current && current.id !== front.id)) {
      setFront((prev) => ({
        id: current?.id ?? null,
        focus: leftElsewhere
          ? { id: current?.id ?? FOCUS_HEADING, mode: "if-lost" }
          : prev.focus,
      }));
    }
  }

  function focusFor(id: string): AutoFocus {
    return front.focus?.id === id ? front.focus.mode : null;
  }

  return { current, setFront, focusFor };
}

function sameIds(a: string[], b: string[]) {
  return a.length === b.length && a.every((id) => b.includes(id));
}
