import { useEffect, useRef, useState } from "react";

// The sentinel sits right after the sticky footer, so it is only on screen
// once the dialog is scrolled to the end; while it is off screen, content is
// scrolling under the footer and the footer shows its divider.
export function useStepFooter() {
  const sentinelRef = useRef<HTMLDivElement>(null);
  const [hasContentBelow, setHasContentBelow] = useState(false);

  useEffect(() => {
    const sentinel = sentinelRef.current;
    if (!sentinel || typeof IntersectionObserver === "undefined") return;
    // A busy page can hand over several queued reports in one call, oldest
    // first, and no later report repeats them while the sentinel stays put,
    // so only the newest says where the dialog is scrolled to now.
    const observer = new IntersectionObserver((entries) => {
      const latest = entries.at(-1);
      if (latest) setHasContentBelow(!latest.isIntersecting);
    });
    observer.observe(sentinel);
    return () => observer.disconnect();
  }, []);

  return { sentinelRef, hasContentBelow };
}
