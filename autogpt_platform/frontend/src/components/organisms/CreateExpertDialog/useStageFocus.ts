import { useEffect, useRef } from "react";

/** When the dialog swaps what it shows, the control that had focus goes with
 *  the old view. Focus then moves to the element marked for the new one
 *  (`data-stage-focus`), rather than dropping to the dialog itself. */
export function useStageFocus(stage: string) {
  const containerRef = useRef<HTMLDivElement>(null);
  const previousStage = useRef(stage);

  useEffect(() => {
    if (previousStage.current === stage) return;
    previousStage.current = stage;
    containerRef.current
      ?.querySelector<HTMLElement>(`[data-stage-focus="${stage}"]`)
      ?.focus();
  }, [stage]);

  return containerRef;
}
