import { useEffect, useRef, useState } from "react";

/** Whether the team row runs on past the screen's edge (a phone with more
 *  teammates than fit), so the row can show there is more to swipe to. */
export function useTeamScroll(count: number) {
  const ref = useRef<HTMLUListElement | null>(null);
  const [hasMore, setHasMore] = useState(false);

  useEffect(() => {
    const list = ref.current;
    if (!list) return;
    function measure() {
      if (!list) return;
      setHasMore(
        Math.ceil(list.scrollLeft + list.clientWidth) < list.scrollWidth - 1,
      );
    }
    measure();
    list.addEventListener("scroll", measure, { passive: true });
    window.addEventListener("resize", measure);
    return () => {
      list.removeEventListener("scroll", measure);
      window.removeEventListener("resize", measure);
    };
  }, [count]);

  return { ref, hasMore };
}
