import { useReducedMotion } from "framer-motion";
import { useState } from "react";
import { isLongStepList, stepWindow, type ExpertTaskStep } from "../../helpers";

interface Args {
  steps: ExpertTaskStep[];
  defaultOpen: boolean;
}

export function useStepList({ steps, defaultOpen }: Args) {
  const [isOpen, setIsOpen] = useState(defaultOpen);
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
