import { useEffect, useReducer, useState } from "react";

// Long enough for what is selected to load, so the line doesn't come and go with
// every other item.
const LOAD_MS = 1_000;

/** Whether the plan's line stands by "New workflow task": whenever what is
 *  selected doesn't have it itself, be it gone, failed or still loading. */
export function useLineByButton(hasSelection: boolean) {
  // A form opened from the view can have a line too, and close before it.
  const [lineCount, setIsLineInView] = useReducer(
    (count: number, isShown: boolean) => count + (isShown ? 1 : -1),
    0,
  );
  const isInView = lineCount > 0;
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
    setIsLineInView,
  };
}
