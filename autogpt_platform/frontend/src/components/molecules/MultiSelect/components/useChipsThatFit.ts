import { useEffect, useLayoutEffect, useRef, useState } from "react";

const MAX_LINES = 2;

/** How many chips to show so that they, and the "+{n}" after them, take two
 *  lines at most. Everything is drawn once to be measured, then cut, before
 *  the browser paints. */
export function useChipsThatFit(labels: string[]) {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  const [fit, setFit] = useState({ key: "", count: 0 });
  const key = JSON.stringify([width, labels]);
  const isMeasured = fit.key === key;

  useEffect(() => {
    if (!ref.current || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(([entry]) =>
      setWidth(Math.round(entry.contentRect.width)),
    );
    observer.observe(ref.current);
    return () => observer.disconnect();
  }, []);

  useLayoutEffect(() => {
    if (isMeasured || !ref.current) return;
    setFit({ key, count: countThatFit(ref.current) });
  }, [isMeasured, key]);

  return { ref, count: isMeasured ? fit.count : labels.length };
}

const ROOM_FOR_COUNT = 40;

function countThatFit(container: HTMLElement) {
  const chips = Array.from(
    container.querySelectorAll<HTMLElement>("[data-chip]"),
  );
  const tops = chips.map((chip) => chip.offsetTop);
  const lines = [...new Set(tops)];
  if (lines.length <= MAX_LINES) return chips.length;
  const count = tops.indexOf(lines[MAX_LINES]);
  const last = chips[count - 1];
  const hasRoom =
    last.offsetLeft + last.offsetWidth + ROOM_FOR_COUNT <=
    container.offsetLeft + container.clientWidth;
  // Without room after it, the last one that fits gives way to "+{n}".
  return hasRoom ? count : Math.max(1, count - 1);
}
