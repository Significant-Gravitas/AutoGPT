import { useEffect, useLayoutEffect, useRef, useState } from "react";

const MAX_LINES = 2;

/** How many chips to show so that they, and the count after them
 *  (`data-count`), take two lines at most. Everything is drawn to be measured,
 *  then cut, before the browser paints. */
export function useChipsThatFit(labels: string[]) {
  const ref = useRef<HTMLDivElement>(null);
  const [resizes, setResizes] = useState(0);
  const [fit, setFit] = useState({ key: "", count: 0 });
  const key = JSON.stringify([resizes, labels]);
  const isMeasured = fit.key === key;
  const observe = useWidthObserver(() => setResizes((count) => count + 1));

  useLayoutEffect(() => {
    if (!ref.current) return;
    if (!isMeasured) setFit({ key, count: countThatFit(ref.current) });
    // Then the count is drawn too. Where it has no room, a chip gives way.
    else if (fit.count > 1 && isCountPastLastLine(ref.current)) {
      setFit({ key, count: fit.count - 1 });
    }
  });

  // A chip can change its size by itself, when its picture arrives.
  useEffect(() => {
    if (ref.current) observe([ref.current, ...getChips(ref.current)]);
  });

  return { ref, count: isMeasured ? fit.count : labels.length };
}

/** Calls back when an element already observed gets another width. */
function useWidthObserver(onResize: () => void) {
  const observer = useRef<ResizeObserver | null>(null);
  const widths = useRef(new WeakMap<Element, number>());

  useEffect(
    () => () => {
      observer.current?.disconnect();
      observer.current = null;
      // React may set the same elements up again: they need observing anew.
      widths.current = new WeakMap();
    },
    [],
  );

  return function observe(elements: HTMLElement[]) {
    if (typeof ResizeObserver === "undefined") return;
    observer.current ??= new ResizeObserver((entries) => {
      let isResized = false;
      for (const { target } of entries) {
        if (!(target instanceof HTMLElement)) continue;
        // A chip that was cut reports that it has no size any more.
        if (!target.isConnected) observer.current?.unobserve(target);
        else if (widths.current.get(target) !== target.offsetWidth) {
          widths.current.set(target, target.offsetWidth);
          isResized = true;
        }
      }
      if (isResized) onResize();
    });
    for (const element of elements) {
      if (widths.current.has(element)) continue;
      widths.current.set(element, element.offsetWidth);
      observer.current.observe(element);
    }
  };
}

function getChips(container: HTMLElement) {
  return Array.from(container.querySelectorAll<HTMLElement>("[data-chip]"));
}

function countThatFit(container: HTMLElement) {
  const tops = getChips(container).map((chip) => chip.offsetTop);
  const lines = [...new Set(tops)];
  return lines.length <= MAX_LINES
    ? tops.length
    : tops.indexOf(lines[MAX_LINES]);
}

function isCountPastLastLine(container: HTMLElement) {
  const count = container.querySelector<HTMLElement>("[data-count]");
  if (!count) return false;
  const tops = getChips(container).map((chip) => chip.offsetTop);
  return (
    new Set(tops).size === MAX_LINES && count.offsetTop > Math.max(...tops)
  );
}
