import {
  useEffect,
  useLayoutEffect,
  useRef,
  type MutableRefObject,
  type RefObject,
} from "react";
import { useStickToBottomContext } from "use-stick-to-bottom";

type StickState = ReturnType<typeof useStickToBottomContext>["state"];

/** Task cards that grow while the chat is held at its end (a task finishing,
 *  with its result and next step) move the scroll by the same height before
 *  the browser draws them, so the reply and messages below stay where they
 *  are. The scroll area catches up only a frame later, so without this the
 *  reply jumps down, then back. Anything else that grew further down is
 *  still brought into view by the scroll area. As with its own hold, a
 *  person who scrolled up is left where they are, and a card that shrinks
 *  is left to the browser and the scroll area. */
export function useHoldEndThroughResize(ref: RefObject<HTMLElement | null>) {
  const { state } = useStickToBottomContext();
  const heightRef = useRef<number | null>(null);

  // A commit that changes the cards (a task's new status) is held in the
  // same task as the change, before any layout: no frame shows the jump,
  // and the browser does not count it as a layout shift.
  useLayoutEffect(() => {
    const node = ref.current;
    if (node) holdEnd({ state, heightRef, height: node.offsetHeight });
  });

  // A card that grows on its own (a list it loads) is held before paint.
  useEffect(() => {
    const node = ref.current;
    if (!node || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(() =>
      holdEnd({ state, heightRef, height: node.offsetHeight }),
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, [ref, state]);
}

function holdEnd({
  state,
  heightRef,
  height,
}: {
  state: StickState | undefined;
  heightRef: MutableRefObject<number | null>;
  height: number;
}) {
  const growth = heightRef.current === null ? 0 : height - heightRef.current;
  heightRef.current = height;
  if (growth <= 0 || !state?.isAtBottom || state.escapedFromLock) return;
  state.scrollTop = state.scrollTop + growth;
}
