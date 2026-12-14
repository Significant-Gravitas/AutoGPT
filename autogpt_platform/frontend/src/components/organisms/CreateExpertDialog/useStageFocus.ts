import { useEffect, useRef } from "react";

/** When the dialog swaps what it shows, the control that had focus goes with
 *  the old view. Focus then moves to the control that opened the view just
 *  left (`data-stage-return`), so stepping back lands where the user was, or
 *  else to the element marked for the new one (`data-stage-focus`), rather
 *  than dropping to the dialog itself. */
export function useStageFocus(stage: string) {
  const containerRef = useRef<HTMLDivElement>(null);
  const previousStage = useRef(stage);

  useEffect(() => {
    const left = previousStage.current;
    if (left === stage) return;
    previousStage.current = stage;
    const container = containerRef.current;
    const target =
      container?.querySelector<HTMLElement>(`[data-stage-return="${left}"]`) ??
      container?.querySelector<HTMLElement>(`[data-stage-focus="${stage}"]`);
    target?.focus();
  }, [stage]);

  return containerRef;
}
