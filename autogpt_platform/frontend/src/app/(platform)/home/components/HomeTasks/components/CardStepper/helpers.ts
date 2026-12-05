import type { KeyboardEvent } from "react";
import { isKey } from "@/lib/keyboard";
import type { HomeTaskCardView } from "../../types";
import { VISIBLE_STEPS } from "../../helpers";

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

export function getStepName(number: number, total: number, label: string) {
  return `Card ${number} of ${total}: ${label}`;
}

/** Left and right arrows move between the steps, Home and End to the ends. */
export function moveFocusBetweenSteps(event: KeyboardEvent<HTMLElement>) {
  const forward = isKey(event, "ArrowRight");
  const back = isKey(event, "ArrowLeft");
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
