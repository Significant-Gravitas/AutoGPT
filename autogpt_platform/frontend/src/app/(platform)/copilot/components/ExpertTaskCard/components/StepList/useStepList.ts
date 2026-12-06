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

export function useStepList({ steps, status, defaultOpen }: Args) {
  const [isOpen, setIsOpen] = useState(defaultOpen);
  const [seenStatus, setSeenStatus] = useState(status);
  // A task stopped while its list was open closes the list: nothing in it
  // moves any more.
  if (status !== seenStatus) {
    setSeenStatus(status);
    if (status === "cancelled") setIsOpen(false);
  }
  const [showAll, setShowAll] = useState(false);
  const reduceMotion = Boolean(useReducedMotion());

  function showAllSteps() {
    setShowAll(true);
  }

  return {
    isOpen,
    setIsOpen,
    reduceMotion,
    showAllSteps,
    window: stepWindow(steps, showAll),
    scrolls: showAll && isLongStepList(steps.length),
  };
}
