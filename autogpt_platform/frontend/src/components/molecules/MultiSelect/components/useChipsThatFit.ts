import { useEffect, useLayoutEffect, useRef, useState } from "react";

const MAX_LINES = 2;
// The count's button is 36px wide on a phone, a little more from 100 on, after
// a gap of 6px.
const ROOM_FOR_COUNT = 44;

/** How many chips to show so that they, and the "+{n}" after them, take two
 *  lines at most. Everything is drawn once to be measured, then cut, before
 *  the browser paints. */
export function useChipsThatFit(labels: string[]) {
  const ref = useRef<HTMLDivElement>(null);
  const [resizes, setResizes] = useState(0);
  const [fit, setFit] = useState({ key: "", count: 0 });
  const key = JSON.stringify([resizes, labels]);
  const isMeasured = fit.key === key;
  const observe = useWidthObserver(() => setResizes((count) => count + 1));

  useLayoutEffect(() => {
    if (isMeasured || !ref.current) return;
    setFit({ key, count: countThatFit(ref.current) });
  }, [isMeasured, key]);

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
  const chips = getChips(container);
  const tops = chips.map((chip) => chip.offsetTop);
  const lines = [...new Set(tops)];
  if (lines.length <= MAX_LINES) return chips.length;
  const count = tops.indexOf(lines[MAX_LINES]);
  // Without room after it, the last one that fits gives way to "+{n}".
  const hasRoom = getRoomAfter(chips[count - 1], container) >= ROOM_FOR_COUNT;
  return hasRoom ? count : Math.max(1, count - 1);
}

function getRoomAfter(chip: HTMLElement, container: HTMLElement) {
  const left = chip.offsetLeft - container.offsetLeft;
  const isRightToLeft =
    container.closest("[dir]")?.getAttribute("dir") === "rtl";
  return isRightToLeft ? left : container.clientWidth - left - chip.offsetWidth;
}
