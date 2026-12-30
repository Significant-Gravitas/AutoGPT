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

function countThatFit(container: HTMLElement) {
  const tops = Array.from(
    container.querySelectorAll<HTMLElement>("[data-chip]"),
    (chip) => chip.offsetTop,
  );
  const lines = [...new Set(tops)];
  if (lines.length <= MAX_LINES) return tops.length;
  // The last one that fits makes room for "+{n}".
  return Math.max(1, tops.indexOf(lines[MAX_LINES]) - 1);
}
