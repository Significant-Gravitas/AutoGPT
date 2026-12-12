import { useState } from "react";
import type { HomeTaskCardView } from "./types";
import type { AutoFocus } from "./useFocusOnMount";

/** Focus goes to the heading once no card is left to land on. */
export const FOCUS_HEADING = "heading";

export interface Front {
  /** The decision in front under Needs you. Pinned once shown, so a feed
   *  read that ranks another ask first never swaps it under the person: a
   *  new ask waits as a step behind it. Results are never in front; Ready
   *  for you shows them all. */
  id: string | null;
  /** Where focus goes next: a card's id, or the heading. */
  focus: { id: string; mode: AutoFocus } | null;
}

/** Which open decision is in front, and where focus goes next. With none
 *  pinned (the first read, or once the one in front was answered), the
 *  first open decision comes to the front. */
export function useFrontCard(
  asks: HomeTaskCardView[],
  open: HomeTaskCardView[],
  answered: Record<string, string>,
  show: (text: string) => void,
) {
  const [front, setFront] = useState<Front>({ id: null, focus: null });
  const [shownId, setShownId] = useState<string | null>(null);
  const pinned = open.find((card) => card.id === front.id) ?? null;
  const current = pinned ?? open[0] ?? null;

  // Another card came to the front without the person moving: pin it. If
  // the one before it went because it was answered somewhere else, say so,
  // as an answer here would, and give focus that fell with it to the card
  // that took its place.
  if ((current?.id ?? null) !== shownId) {
    setShownId(current?.id ?? null);
    const left = asks.find((card) => card.id === shownId);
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
