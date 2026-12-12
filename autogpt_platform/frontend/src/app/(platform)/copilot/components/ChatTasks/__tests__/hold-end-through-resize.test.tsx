import { act, cleanup, render } from "@/tests/integrations/test-utils";
import { useRef } from "react";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { useHoldEndThroughResize } from "../useHoldEndThroughResize";

const stick = vi.hoisted(() => ({
  state: { isAtBottom: true, escapedFromLock: false, scrollTop: 600 },
}));
vi.mock("use-stick-to-bottom", () => ({
  useStickToBottomContext: () => ({ state: stick.state }),
}));

// The page has no layout here: the cards' height is whatever a test says.
const layout = { height: 300 };
const observers: (() => void)[] = [];

class FakeResizeObserver {
  constructor(callback: () => void) {
    observers.push(callback);
  }
  observe() {}
  disconnect() {}
}

function Cards({ status }: { status: string }) {
  const ref = useRef<HTMLDivElement>(null);
  useHoldEndThroughResize(ref);
  return <div ref={ref} data-status={status} />;
}

function resizeOnItsOwn(height: number) {
  layout.height = height;
  act(() => observers.forEach((callback) => callback()));
}

beforeEach(() => {
  observers.length = 0;
  layout.height = 300;
  vi.stubGlobal("ResizeObserver", FakeResizeObserver);
  vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockImplementation(
    () => layout.height,
  );
  Object.assign(stick.state, {
    isAtBottom: true,
    escapedFromLock: false,
    scrollTop: 600,
  });
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("task cards that change height at the end of the chat", () => {
  test("a card that grows as it renders moves the scroll with it, so what is below stays still", () => {
    const { rerender } = render(<Cards status="working" />);
    expect(stick.state.scrollTop).toBe(600);

    layout.height = 339;
    rerender(<Cards status="done" />);
    expect(stick.state.scrollTop).toBe(639);
  });

  test("a card that grows on its own is held too, once", () => {
    const { rerender } = render(<Cards status="working" />);
    resizeOnItsOwn(430);
    expect(stick.state.scrollTop).toBe(730);

    rerender(<Cards status="working" />);
    resizeOnItsOwn(430);
    expect(stick.state.scrollTop).toBe(730);
  });

  test("a card that shrinks leaves the scroll to the browser", () => {
    const { rerender } = render(<Cards status="working" />);
    layout.height = 200;
    rerender(<Cards status="done" />);
    expect(stick.state.scrollTop).toBe(600);
  });

  test("a person who scrolled up stays where they are", () => {
    const { rerender } = render(<Cards status="working" />);
    Object.assign(stick.state, { isAtBottom: false, escapedFromLock: true });
    layout.height = 430;
    rerender(<Cards status="done" />);
    resizeOnItsOwn(500);
    expect(stick.state.scrollTop).toBe(600);
  });
});
