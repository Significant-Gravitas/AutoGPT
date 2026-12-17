import { useReducedMotion } from "framer-motion";
import { useState } from "react";
import {
  isLongStepList,
  stepWindow,
  type ExpertTaskStatus,
  type ExpertTaskStep,
} from "../../helpers";

interface Args {
  steps: ExpertTaskStep[];
  status?: ExpertTaskStatus;
  defaultOpen: boolean;
}

/** Work that ends closes the list, so a card that finishes while the person
 *  watches looks as it does when they come back. The work can end from
 *  Needs you as well as Working: after an answer typed in the chat, the card
 *  shows Needs you again until the task's record catches up. */
const OPEN_STATUSES: ReadonlySet<ExpertTaskStatus> = new Set([
  "working",
  "needs_you",
]);
const CLOSES_AFTER_WORK: ReadonlySet<ExpertTaskStatus> = new Set([
  "done",
  "stuck",
  "scheduled",
]);

export function useStepList({ steps, status, defaultOpen }: Args) {
  const [isOpen, setIsOpen] = useState(defaultOpen);
  const [touched, setTouched] = useState(false);
  const [seenStatus, setSeenStatus] = useState(status);
  if (status !== seenStatus) {
    setSeenStatus(status);
    // A stopped task closes its list: nothing in it moves any more. Work
    // that ends closes it too, unless the person opened or closed it.
    // Moving into Needs you leaves the list as it is.
    const workEnded =
      seenStatus !== undefined &&
      OPEN_STATUSES.has(seenStatus) &&
      status !== undefined &&
      CLOSES_AFTER_WORK.has(status);
    if (status === "cancelled" || (workEnded && !touched)) setIsOpen(false);
  }
  const [showAll, setShowAll] = useState(false);
  const reduceMotion = Boolean(useReducedMotion());

  function toggle(open: boolean) {
    setTouched(true);
    setIsOpen(open);
  }

  function showAllSteps() {
    setShowAll(true);
  }

  return {
    isOpen,
    toggle,
    reduceMotion,
    showAllSteps,
    window: stepWindow(steps, showAll),
    scrolls: showAll && isLongStepList(steps.length),
  };
}
