import {
  act,
  fireEvent,
  render,
  screen,
} from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { JUMP_ATTRIBUTE, JUMP_FADE_MS, JUMP_HOLD_MS } from "../jumpHighlight";
import { useTaskJumpHighlight } from "../useTaskJumpHighlight";
import { reducedMotion } from "./framerMotionMock";

vi.mock(
  "framer-motion",
  async () => (await import("./framerMotionMock")).framerMotionMock,
);

// The chat as a jump meets it: the wrapper around the scroll area (the
// conversation's log), the scroll area, and its content, whose top padding
// is the room the chat keeps for the Expert's header pill.
const HEADER_ROOM = 56;

interface HarnessProps {
  withScroller?: boolean;
}

function Harness({ withScroller = true }: HarnessProps) {
  const jump = useTaskJumpHighlight();
  return (
    <div role="log">
      <div data-testid="scroller">
        <div style={{ paddingTop: HEADER_ROOM }}>
          <div data-testid="start">Can you follow up?</div>
          <div data-testid="card">Task card</div>
        </div>
      </div>
      <button
        type="button"
        onClick={() =>
          jump.jumpTo(
            [
              document.querySelector('[data-testid="start"]'),
              document.querySelector('[data-testid="card"]'),
            ],
            withScroller
              ? document.querySelector<HTMLElement>('[data-testid="scroller"]')
              : null,
          )
        }
      >
        Jump
      </button>
    </div>
  );
}

function rect(top: number) {
  return {
    top,
    bottom: top + 120,
    left: 0,
    right: 600,
    width: 600,
    height: 120,
    x: 0,
    y: top,
    toJSON: () => ({}),
  } as DOMRect;
}

/** Puts the scroll area 100 px down the page, 300 px into a 2,000 px chat
 *  in a 662 px pane, and the start's top `startTop` px down the page. */
function placeChat(startTop: number) {
  const scroller = screen.getByTestId("scroller");
  const scrollTo = vi.fn();
  Object.assign(scroller, { scrollTo });
  for (const [name, value] of [
    ["scrollTop", 300],
    ["scrollHeight", 2000],
    ["clientHeight", 662],
  ] as const) {
    Object.defineProperty(scroller, name, {
      configurable: true,
      writable: true,
      value,
    });
  }
  scroller.getBoundingClientRect = () => rect(100);
  screen.getByTestId("start").getBoundingClientRect = () => rect(startTop);
  screen.getByTestId("card").getBoundingClientRect = () => rect(startTop + 80);
  return scrollTo;
}

const originalScrollIntoView = Element.prototype.scrollIntoView;
let scrollIntoView: ReturnType<typeof vi.fn<Element["scrollIntoView"]>>;

beforeEach(() => {
  vi.useFakeTimers();
  scrollIntoView = vi.fn<Element["scrollIntoView"]>();
  Element.prototype.scrollIntoView = scrollIntoView;
});

afterEach(() => {
  vi.useRealTimers();
  Element.prototype.scrollIntoView = originalScrollIntoView;
  reducedMotion.value = false;
});

describe("useTaskJumpHighlight", () => {
  test("marks the start and the card for a moment", () => {
    render(<Harness />);
    placeChat(500);
    fireEvent.click(screen.getByRole("button", { name: "Jump" }));

    const start = screen.getByTestId("start");
    const card = screen.getByTestId("card");
    expect(start.getAttribute(JUMP_ATTRIBUTE)).toBe("on");
    expect(card.getAttribute(JUMP_ATTRIBUTE)).toBe("on");
    expect(start.className).toContain("duration-slow");

    act(() => vi.advanceTimersByTime(JUMP_HOLD_MS));
    expect(start.getAttribute(JUMP_ATTRIBUTE)).toBe("fading");

    act(() => vi.advanceTimersByTime(JUMP_FADE_MS));
    expect(start.hasAttribute(JUMP_ATTRIBUTE)).toBe(false);
    expect(start.className).toBe("");
  });

  test("scrolls only the chat's own scroll area, to put the start's top under the header pill", () => {
    render(<Harness />);
    const scrollTo = placeChat(500);
    fireEvent.click(screen.getByRole("button", { name: "Jump" }));

    // 500 down the page, less the scroll area's 100, plus the 300 it has
    // scrolled, less the header's room: where a chat's first message sits.
    expect(scrollTo).toHaveBeenCalledWith({
      top: 500 - 100 + 300 - HEADER_ROOM,
      behavior: "smooth",
    });
    expect(scrollTo).toHaveBeenCalledTimes(1);
    // scrollIntoView also scrolls the wrapper around the scroll area, which
    // hides its overflow: the chat is left pushed up over a blank pane.
    expect(scrollIntoView).not.toHaveBeenCalled();
  });

  test("a start near the end of the chat lands as far down as the chat scrolls", () => {
    render(<Harness />);
    const scrollTo = placeChat(1600);
    fireEvent.click(screen.getByRole("button", { name: "Jump" }));

    expect(scrollTo).toHaveBeenCalledWith({
      top: 2000 - 662,
      behavior: "smooth",
    });
    expect(scrollIntoView).not.toHaveBeenCalled();
  });

  test("with no scroll area to move, it only marks the targets", () => {
    render(<Harness withScroller={false} />);
    fireEvent.click(screen.getByRole("button", { name: "Jump" }));

    expect(scrollIntoView).not.toHaveBeenCalled();
    expect(screen.getByTestId("start").getAttribute(JUMP_ATTRIBUTE)).toBe("on");
    expect(screen.getByTestId("card").getAttribute(JUMP_ATTRIBUTE)).toBe("on");
  });

  test("the mark keeps its colour on a card that has keyboard focus", () => {
    render(<Harness />);
    placeChat(500);
    fireEvent.click(screen.getByRole("button", { name: "Jump" }));

    const card = screen.getByTestId("card");
    expect(card.classList.contains("focus-visible:outline-border-strong")).toBe(
      true,
    );

    act(() => vi.advanceTimersByTime(JUMP_HOLD_MS));
    expect(card.classList.contains("focus-visible:outline-border-strong")).toBe(
      false,
    );
    expect(card.classList.contains("focus-visible:outline-transparent")).toBe(
      true,
    );
  });

  test("the mark uses the neutral border role, never brand", () => {
    render(<Harness />);
    placeChat(500);
    fireEvent.click(screen.getByRole("button", { name: "Jump" }));

    for (const target of [
      screen.getByTestId("start"),
      screen.getByTestId("card"),
    ]) {
      expect(target.classList.contains("outline-border-strong")).toBe(true);
      expect(target.className).not.toMatch(/brand/);
    }
  });

  test("with reduced motion it jumps without gliding or fading", () => {
    reducedMotion.value = true;
    render(<Harness />);
    const scrollTo = placeChat(500);
    fireEvent.click(screen.getByRole("button", { name: "Jump" }));

    const start = screen.getByTestId("start");
    expect(scrollTo).toHaveBeenCalledWith({
      top: 500 - 100 + 300 - HEADER_ROOM,
      behavior: "auto",
    });
    expect(scrollIntoView).not.toHaveBeenCalled();
    expect(start.className).not.toContain("transition");

    act(() => vi.advanceTimersByTime(JUMP_HOLD_MS));
    expect(start.hasAttribute(JUMP_ATTRIBUTE)).toBe(false);
  });

  test("unmounting clears the mark", () => {
    const { unmount } = render(<Harness />);
    placeChat(500);
    fireEvent.click(screen.getByRole("button", { name: "Jump" }));
    const card = screen.getByTestId("card");
    unmount();
    expect(card.hasAttribute(JUMP_ATTRIBUTE)).toBe(false);
  });
});
