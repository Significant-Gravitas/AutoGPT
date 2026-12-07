import type { FocusEvent, KeyboardEvent } from "react";
import { isKey } from "@/lib/keyboard";
import type { HomeTaskCardView } from "../../types";
import { needsAnswer, VISIBLE_STEPS } from "../../helpers";

/** Three steps show; the current one always among them. */
export function getVisibleSteps(open: HomeTaskCardView[], currentId: string) {
  const index = open.findIndex((card) => card.id === currentId);
  if (index < VISIBLE_STEPS) return open.slice(0, VISIBLE_STEPS);
  return [...open.slice(0, VISIBLE_STEPS - 1), open[index]];
}

export function getStepNumber(
  open: HomeTaskCardView[],
  card: HomeTaskCardView,
  doneCount: number,
) {
  return doneCount + open.indexOf(card) + 1;
}

/** A step's name: its visible label first, then the task it is for and its
 *  place, so a screen reader hears the words on screen first. */
export function getStepName(
  number: number,
  total: number,
  label: string,
  title?: string,
) {
  const what = title && title !== label ? `${label}: ${title}` : label;
  return `${what}, card ${number} of ${total}`;
}

/** A row of the list of every card: its visible first line, then its place. */
export function getListName(
  number: number,
  total: number,
  card: HomeTaskCardView,
) {
  return `${card.title || card.label}, card ${number} of ${total}`;
}

/** The list's title says what it holds, counted as the heading counts:
 *  asks need you, results are new to look at ("3 need you, 1 new result"). */
export function getListTitle(open: HomeTaskCardView[]) {
  const needs = open.filter(needsAnswer).length;
  const results = open.length - needs;
  const parts = [
    needs > 0 ? `${needs} ${needs === 1 ? "needs" : "need"} you` : null,
    results > 0
      ? `${results} new ${results === 1 ? "result" : "results"}`
      : null,
  ].filter(Boolean);
  return parts.join(", ");
}

type MoveKey = "ArrowRight" | "ArrowLeft" | "ArrowDown" | "ArrowUp";

/** The arrow keys move focus between the buttons inside, Home and End to
 *  the ends, wrapping round: right and left between the steps, down and up
 *  down the list of every card. Keys from a popover the group opened (it
 *  sits in a portal) are left to that popover. */
export function moveFocusWithKeys(
  event: KeyboardEvent<HTMLElement>,
  keys: { next: MoveKey; prev: MoveKey },
) {
  if (!event.currentTarget.contains(event.target as Node)) return;
  const forward = isKey(event, keys.next);
  const back = isKey(event, keys.prev);
  const first = isKey(event, "Home");
  const last = isKey(event, "End");
  if (!forward && !back && !first && !last) return;
  const buttons = Array.from(
    event.currentTarget.querySelectorAll<HTMLButtonElement>(
      "button:not([disabled])",
    ),
  );
  if (!buttons.length) return;
  event.preventDefault();
  const index = buttons.indexOf(document.activeElement as HTMLButtonElement);
  const next = first
    ? 0
    : last
      ? buttons.length - 1
      : (index + (forward ? 1 : -1) + buttons.length) % buttons.length;
  buttons[next]?.focus();
}

/** Tab wraps round the list without scrolling it, so a row that takes focus
 *  out of view is brought into view, with its ring. */
export function revealRow(event: FocusEvent<HTMLElement>) {
  event.currentTarget.scrollIntoView({ block: "nearest" });
}
