import { useEffect, type MutableRefObject } from "react";
import { useStickToBottomContext } from "use-stick-to-bottom";

/** Hands the scroll area's "let go of the end" to the chat's tasks, so a
 *  jump to a card higher up is not pulled back down by the next resize.
 *  Called inside the scroll area, which owns that hold. */
export function useScrollRelease(
  targetRef: MutableRefObject<(() => void) | null>,
) {
  const { stopScroll } = useStickToBottomContext();
  useEffect(() => {
    targetRef.current = stopScroll ?? null;
    return () => {
      targetRef.current = null;
    };
  }, [targetRef, stopScroll]);
}
