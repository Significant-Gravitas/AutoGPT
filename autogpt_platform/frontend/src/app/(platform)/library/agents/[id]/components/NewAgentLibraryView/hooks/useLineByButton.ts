import { useEffect, useState } from "react";

// Long enough for what is selected to load, so the line doesn't come and go with
// every other item.
const LOAD_MS = 1_000;

/** Whether the plan's line stands by "New workflow task": whenever what is
 *  selected doesn't have it itself, be it gone, failed or still loading. */
export function useLineByButton(hasSelection: boolean) {
  const [isInView, setIsInView] = useState(false);
  const [isMissing, setIsMissing] = useState(false);

  useEffect(() => {
    if (isInView) {
      setIsMissing(false);
      return;
    }
    const timer = setTimeout(() => setIsMissing(true), LOAD_MS);
    return () => clearTimeout(timer);
  }, [isInView]);

  return {
    isLineByButton: !isInView && (!hasSelection || isMissing),
    setIsLineInView: setIsInView,
  };
}
