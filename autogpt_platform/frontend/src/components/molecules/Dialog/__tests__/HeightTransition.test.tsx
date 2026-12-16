import { renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { useHeightTransition } from "../useHeightTransition";

interface FakeAnimation {
  keyframes: Keyframe[];
  currentTime: number;
  isCancelled: boolean;
  cancel: () => void;
  onfinish: (() => void) | null;
}

let reportResize: () => void;
let now = 0;
let prefersReducedMotion = false;

// A dialog whose natural height the test sets, and whose height on screen,
// while an animation holds it, is whatever the test says it has reached.
function buildDialog() {
  const popup = document.createElement("div");
  popup.innerHTML = `
    <div data-slot="dialog-viewport">
      <div data-testid="content">
        <div data-testid="leaving"><div data-slot="dialog-footer" id="old"></div></div>
        <div data-slot="dialog-footer" id="footer"></div>
      </div>
    </div>`;
  document.body.append(popup);

  const state = { natural: 300, shown: 300 };
  const heights: FakeAnimation[] = [];
  const rides: FakeAnimation[] = [];

  function animateInto(list: FakeAnimation[]) {
    return (keyframes: Keyframe[]) => {
      const animation: FakeAnimation = {
        keyframes,
        currentTime: 0,
        isCancelled: false,
        cancel: () => (animation.isCancelled = true),
        onfinish: null,
      };
      list.push(animation);
      return animation as unknown as Animation;
    };
  }

  popup.animate = animateInto(heights) as typeof popup.animate;
  popup
    .querySelectorAll<HTMLElement>("[data-slot=dialog-footer]")
    .forEach(
      (footer) =>
        (footer.animate = animateInto(rides) as typeof footer.animate),
    );
  Object.defineProperty(popup, "offsetHeight", {
    get: () => {
      const last = heights[heights.length - 1];
      return last && !last.isCancelled ? state.shown : state.natural;
    },
  });

  function change(natural: number, at: number) {
    state.natural = natural;
    now = at;
    reportResize();
  }

  return { popup, state, heights, rides, change };
}

beforeEach(() => {
  now = 0;
  prefersReducedMotion = false;
  vi.spyOn(performance, "now").mockImplementation(() => now);
  vi.stubGlobal(
    "ResizeObserver",
    class {
      constructor(callback: () => void) {
        reportResize = callback;
      }
      observe() {}
      unobserve() {}
      disconnect() {}
    },
  );
  vi.stubGlobal("matchMedia", () => ({ matches: prefersReducedMotion }));
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  document.body.innerHTML = "";
});

describe("a dialog whose content changes size", () => {
  test("eases up to a taller height, with its footer on the bottom edge", () => {
    const { popup, heights, rides, change } = buildDialog();
    popup.querySelector<HTMLElement>("[data-testid=leaving]")!.style.position =
      "absolute";
    renderHook(() => useHeightTransition(popup));

    change(500, 1000);

    expect(heights).toHaveLength(1);
    expect(heights[0].keyframes).toEqual([
      { maxHeight: "300px" },
      { maxHeight: "500px" },
    ]);
    expect(popup.dataset.resizing).toBe("");
    // Only the footer that ends the content rides; the one in a view that is
    // leaving stays where it was.
    expect(rides).toHaveLength(1);
    expect(rides[0].keyframes).toEqual([
      { translate: "0 -200px" },
      { translate: "0 0" },
    ]);
  });

  test("eases down to a shorter height without squeezing its content", () => {
    const { popup, heights, change } = buildDialog();
    renderHook(() => useHeightTransition(popup));

    change(180, 1000);

    expect(heights[0].keyframes).toEqual([
      { minHeight: "300px" },
      { minHeight: "180px" },
    ]);
  });

  test("turns round from where it has reached when the content changes again", () => {
    const { popup, state, heights, change } = buildDialog();
    renderHook(() => useHeightTransition(popup));

    change(500, 1000);
    state.shown = 420;
    change(300, 1100);

    expect(heights[0].isCancelled).toBe(true);
    expect(heights[1].keyframes).toEqual([
      { minHeight: "420px" },
      { minHeight: "300px" },
    ]);
  });

  test("carries on, not over, when something inside moves without changing the height", () => {
    const { popup, state, heights, change } = buildDialog();
    renderHook(() => useHeightTransition(popup));

    change(500, 1000);
    state.shown = 420;
    heights[0].currentTime = 120;
    change(500, 1016);

    expect(heights[1].keyframes).toEqual(heights[0].keyframes);
    expect(heights[1].currentTime).toBe(120);
  });

  test("lets go of the height once it has arrived", () => {
    const { popup, heights, change } = buildDialog();
    renderHook(() => useHeightTransition(popup));

    change(500, 1000);
    heights[0].onfinish?.();

    expect(popup.dataset.resizing).toBeUndefined();
  });

  test("follows content that is already moving frame by frame", () => {
    const { popup, state, heights, change } = buildDialog();
    renderHook(() => useHeightTransition(popup));

    change(320, 1000);
    state.shown = 302;
    change(340, 1016);
    state.shown = 306;
    change(360, 1032);

    expect(heights).toHaveLength(2);
    expect(heights[1].isCancelled).toBe(true);
    expect(popup.dataset.resizing).toBeUndefined();
  });

  test("jumps for someone who asked for less motion", () => {
    prefersReducedMotion = true;
    const { popup, heights, change } = buildDialog();
    renderHook(() => useHeightTransition(popup));

    change(500, 1000);

    expect(heights).toHaveLength(0);
    expect(popup.dataset.resizing).toBeUndefined();
  });

  test("jumps while the window itself is being resized", () => {
    const { popup, heights, change } = buildDialog();
    renderHook(() => useHeightTransition(popup));

    now = 950;
    window.dispatchEvent(new Event("resize"));
    change(500, 1000);

    expect(heights).toHaveLength(0);
  });

  test("lets go of the height when the dialog closes mid-change", () => {
    const { popup, heights, change } = buildDialog();
    const { unmount } = renderHook(() => useHeightTransition(popup));

    change(500, 1000);
    unmount();

    expect(heights[0].isCancelled).toBe(true);
    expect(popup.dataset.resizing).toBeUndefined();
  });
});
