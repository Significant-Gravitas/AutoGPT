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

/** A turn that ends the work closes the list it opened, so a card that
 *  finishes while the person watches looks as it does when they come back. */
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
    const workEnded =
      seenStatus === "working" &&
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
