import type { HomeTaskCardView } from "../HomeTasks/types";
import { ownerOf } from "./cardHelpers";

/** Cards whose stepper tags would read the same are told apart: the second
 *  of Frankie's sign-ins is "Frankie's 2nd sign-in". A tag with no owner
 *  ("10 folders") gives way to the task's title. */
export function withDistinctLabels(cards: HomeTaskCardView[]) {
  const seen = new Map<string, number>();
  return cards.map((card) => {
    const nth = (seen.get(card.label) ?? 0) + 1;
    seen.set(card.label, nth);
    return nth === 1 ? card : { ...card, label: nthLabel(card, nth) };
  });
}

function nthLabel(card: HomeTaskCardView, nth: number) {
  const owner = `${ownerOf(card.expert.name)} `;
  if (card.label.startsWith(owner)) {
    return `${owner}${ordinal(nth)} ${card.label.slice(owner.length)}`;
  }
  return card.title || `${card.label} (${nth})`;
}

const SUFFIXES = ["th", "st", "nd", "rd"];

function ordinal(count: number) {
  const tens = count % 100;
  if (tens >= 11 && tens <= 13) return `${count}th`;
  return `${count}${SUFFIXES[count % 10] ?? "th"}`;
}
