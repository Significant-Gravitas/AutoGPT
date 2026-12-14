import { duration, ease } from "@/components/styles/motion";
import { useEffect } from "react";
import {
  footersAtTheEnd,
  heightKeyframes,
  isSameHeight,
  nextStreak,
  shouldFollow,
} from "./heightTransition";

const TIMING = {
  duration: duration.slow * 1000,
  easing: `cubic-bezier(${ease.drawer.join(", ")})`,
};

const VIEWPORT_SELECTOR =
  '[data-slot="dialog-viewport"], [data-slot="drawer-viewport"]';

/** When what a dialog shows changes size, the dialog eases to its new height
 *  instead of jumping, and a footer at the end of the content stays on the
 *  bottom edge the whole way. Nothing is set at rest: the height is held only
 *  for the length of the change, on the popup itself, so no caller's layout
 *  changes. Takes the popup as an element, not a ref: the portal mounts it
 *  after the first effects have run. */
export function useHeightTransition(popup: HTMLElement | null) {
  useEffect(() => {
    const viewport = popup?.querySelector<HTMLElement>(VIEWPORT_SELECTOR);
    if (!popup || !viewport || typeof popup.animate !== "function") return;

    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
    let running: Animation[] = [];
    let current = { from: 0, to: 0 };
    let settledHeight = popup.offsetHeight;
    let lastChangeAt = -Infinity;
    let lastWindowResizeAt = -Infinity;
    let streak = 0;

    function stop(target: HTMLElement) {
      const stopped = running;
      running = [];
      stopped.forEach((animation) => animation.cancel());
      delete target.dataset.resizing;
    }

    function start(target: HTMLElement, content: HTMLElement, startAt = 0) {
      const { from, to } = current;
      const height = target.animate(heightKeyframes(from, to), TIMING);
      const rides = footersAtTheEnd(target, content).map((footer) =>
        footer.animate(
          [{ translate: `0 ${from - to}px` }, { translate: "0 0" }],
          TIMING,
        ),
      );
      const started = [height, ...rides];
      started.forEach((animation) => (animation.currentTime = startAt));
      height.onfinish = () => {
        if (running === started) stop(target);
      };
      running = started;
      target.dataset.resizing = "";
    }

    function onContentChange(target: HTMLElement, content: HTMLElement) {
      const now = performance.now();
      const isRunning = running.length > 0;
      const elapsed = Number(running[0]?.currentTime ?? 0);
      const shownHeight = isRunning ? target.offsetHeight : settledHeight;
      stop(target);
      const naturalHeight = target.offsetHeight;
      settledHeight = naturalHeight;

      // Something inside moved without changing where the dialog is going.
      if (isRunning && isSameHeight(naturalHeight, current.to)) {
        start(target, content, elapsed);
        return;
      }

      streak = nextStreak({ streak, now, lastChangeAt });
      lastChangeAt = now;
      const isFollowing = shouldFollow({
        streak,
        sinceWindowResize: now - lastWindowResizeAt,
        prefersReducedMotion: reducedMotion.matches,
        from: shownHeight,
        to: naturalHeight,
      });
      if (isFollowing) return;

      current = { from: shownHeight, to: naturalHeight };
      start(target, content);
    }

    const sizes = new ResizeObserver(() => onContentChange(popup, viewport));
    const children = new MutationObserver((records) => {
      let hasRemoved = false;
      records.forEach((record) => {
        record.removedNodes.forEach((node) => {
          if (!(node instanceof Element)) return;
          sizes.unobserve(node);
          hasRemoved = true;
        });
        record.addedNodes.forEach((node) => {
          if (node instanceof Element) sizes.observe(node);
        });
      });
      // A child that left has no size to report, so nothing else would say so.
      if (hasRemoved) onContentChange(popup, viewport);
    });
    function onWindowResize() {
      lastWindowResizeAt = performance.now();
    }

    Array.from(viewport.children).forEach((child) => sizes.observe(child));
    children.observe(viewport, { childList: true });
    window.addEventListener("resize", onWindowResize);

    return () => {
      sizes.disconnect();
      children.disconnect();
      window.removeEventListener("resize", onWindowResize);
      stop(popup);
    };
  }, [popup]);
}
