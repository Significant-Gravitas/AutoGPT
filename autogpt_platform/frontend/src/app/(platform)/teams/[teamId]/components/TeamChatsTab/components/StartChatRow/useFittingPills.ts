"use client";

import { useEffect, useLayoutEffect, useRef, useState } from "react";

import { countFittingPills } from "../../helpers";

// `gap-2` between the pills, and the round button after them.
const GAP = 8;
const MORE_WIDTH = 40;

/** How many of the row's pills fit on one line. They are all there for the
 *  first layout, which measures them before anything is painted. */
export function useFittingPills(ids: string[]) {
  const key = ids.join();
  const rowRef = useRef<HTMLDivElement>(null);
  const [measured, setMeasured] = useState<{ key: string; widths: number[] }>();
  const [available, setAvailable] = useState(0);
  const isMeasured = measured?.key === key;

  useLayoutEffect(() => {
    const row = rowRef.current;
    if (!row || isMeasured) return;
    setAvailable(row.clientWidth);
    setMeasured({
      key,
      widths: Array.from(
        row.children,
        (pill) => pill.getBoundingClientRect().width,
      ),
    });
  }, [isMeasured, key]);

  useEffect(() => {
    const row = rowRef.current;
    if (!row) return;
    const observer = new ResizeObserver(() => setAvailable(row.clientWidth));
    observer.observe(row);
    return () => observer.disconnect();
  }, []);

  return {
    rowRef,
    fitting:
      isMeasured && available > 0
        ? countFittingPills(measured.widths, available, GAP, MORE_WIDTH)
        : ids.length,
  };
}
