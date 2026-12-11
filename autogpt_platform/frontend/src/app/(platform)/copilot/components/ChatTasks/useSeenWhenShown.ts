import { useEffect, useRef } from "react";

/** Calls `onSeen` once, the first time the element is at least partly on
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
    // of them on screen counts, as no later report repeats it.
    const observer = new IntersectionObserver(
      (entries) => {
        if (!entries.some((entry) => entry.isIntersecting)) return;
        observer.disconnect();
        see();
      },
      { threshold: 0.3 },
    );
    observer.observe(element);
    return () => observer.disconnect();
  }, [enabled]);

  return ref;
}
