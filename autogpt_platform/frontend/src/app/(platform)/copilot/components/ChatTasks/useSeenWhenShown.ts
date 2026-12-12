import { useEffect, useRef } from "react";

/** How much of the element must be on screen for it to count as shown. */
const SHOWN_RATIO = 0.3;

/** Calls `onSeen` once, the first time at least 30% of the element is on
 *  screen while `enabled`: a finished task's result has been shown. The
 *  latest `onSeen` is called, so a new one each render does not start the
 *  watch over. */
export function useSeenWhenShown(enabled: boolean, onSeen: () => void) {
  const ref = useRef<HTMLDivElement>(null);
  const done = useRef(false);
  const latest = useRef(onSeen);
  useEffect(() => {
    latest.current = onSeen;
  });

  useEffect(() => {
    const element = ref.current;
    if (!enabled || done.current || !element) return;
    function see() {
      if (done.current) return;
      done.current = true;
      latest.current();
    }
    if (typeof IntersectionObserver === "undefined") {
      see();
      return;
    }
    // A busy page can hand over several reports at once, oldest first: any
    // of them on screen counts, as no later report repeats it. Firefox and
    // Safari say an element is intersecting at any overlap, whatever the
    // threshold, so the ratio is checked too.
    const observer = new IntersectionObserver(
      (entries) => {
        if (!entries.some(isShown)) return;
        observer.disconnect();
        see();
      },
      { threshold: SHOWN_RATIO },
    );
    observer.observe(element);
    return () => observer.disconnect();
  }, [enabled]);

  return ref;
}

function isShown(entry: IntersectionObserverEntry) {
  return entry.isIntersecting && entry.intersectionRatio >= SHOWN_RATIO;
}
