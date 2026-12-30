import type { HomeTaskCardView, HomeTaskExpertView } from "./types";
import type { HomeTaskCardPlace } from "./handlerTypes";

export function plural(count: number, one: string, many: string) {
  return `${count} ${count === 1 ? one : many}`;
}

/** "Maximiliana" for "Maximiliana Alexandrova-Featherstonehaugh". */
export function firstName(name: string) {
  return name.trim().split(/\s+/)[0] || name;
}

export function expertKey(expert: HomeTaskExpertView) {
  return expert.id ?? "otto";
}

/** Results are new work to look at; every other kind needs an answer. */
export function needsAnswer(card: HomeTaskCardView) {
  return card.kind !== "result";
}

/** A result nobody has looked at yet: one seen stays for the day, but only
 *  these count as new. */
export function isNewResult(card: HomeTaskCardView) {
  return card.kind === "result" && !card.result?.seen;
}

/** The grid Home's cards sit in: two to a row from 780 px of Home's width,
 *  so a card with nothing on its right takes one column, as a result does. */
export const CARD_GRID = "grid gap-3.5 @min-[780px]:grid-cols-2";

export function listNames(names: string[]) {
  if (names.length < 2) return names.join("");
  return `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;
}

/** Cards still waiting, in feed order, with skipped ones at the back. */
export function getOpenCards(
  cards: HomeTaskCardView[],
  answered: Record<string, string>,
  skipped: string[],
) {
  const isSkipped = (card: HomeTaskCardView) =>
    card.skipped || skipped.includes(card.id);
  const waiting = cards.filter((card) => !card.answered && !answered[card.id]);
  return [
    ...waiting.filter((card) => !isSkipped(card)),
    ...waiting.filter(isSkipped),
  ];
}

/** Where *card* stands among the *open* cards. */
export function placeOf(
  card: HomeTaskCardView,
  open: HomeTaskCardView[],
): HomeTaskCardPlace {
  const position = open.findIndex((item) => item.id === card.id);
  return { position: Math.max(0, position), total: open.length };
}

export const ANSWERED_ELSEWHERE = "Answered elsewhere";

/** The card that takes this one's place: the one after it, else the first. */
export function nextCardAfter(
  card: HomeTaskCardView,
  open: HomeTaskCardView[],
): HomeTaskCardView | null {
  const index = open.findIndex((item) => item.id === card.id);
  const rest = open.filter((item) => item.id !== card.id);
  return rest[index] ?? rest[0] ?? null;
}

/** How many of *cards* were answered, here or elsewhere. */
export function getDoneCount(
  cards: HomeTaskCardView[],
  answered: Record<string, string>,
) {
  return cards.filter((card) => card.answered || answered[card.id]).length;
}

export const VISIBLE_STEPS = 3;

/** "6 tasks finished this week", or over the trial while its receipt
 *  leads. */
export function finishedLabel(
  count: number,
  period: "week" | "trial" = "week",
) {
  const when = period === "trial" ? "during your trial" : "this week";
  return `${plural(count, "task", "tasks")} finished ${when}`;
}
