import { useEffect, type MutableRefObject } from "react";
import { useStickToBottomContext } from "use-stick-to-bottom";

/** Hands the scroll area's "let go of the end", and the scroll area itself,
 *  to the chat's tasks, so a jump to a card higher up moves only the chat
 *  and is not pulled back down by the next resize. Called inside the scroll
 *  area, which owns that hold. */
export function useScrollRelease(
  targetRef: MutableRefObject<(() => void) | null>,
  scrollAreaRef: MutableRefObject<(() => HTMLElement | null) | null>,
) {
  const { stopScroll, scrollRef } = useStickToBottomContext();
  useEffect(() => {
    targetRef.current = stopScroll ?? null;
    scrollAreaRef.current = () => scrollRef.current ?? null;
    return () => {
      targetRef.current = null;
      scrollAreaRef.current = null;
    };
  }, [targetRef, scrollAreaRef, stopScroll, scrollRef]);
}
