import { act, render, screen } from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { OverflowText } from "../OverflowText";

// jsdom lays nothing out, so the widths the component reads are stubbed: a
// head 120px wide and a kept end 40px wide, in a row whose width the test
// sets.
const HEAD_WIDTH = 120;
const TAIL_WIDTH = 40;
let rowWidth = 0;

class FakeResizeObserver {
  static instances: FakeResizeObserver[] = [];
  private observed: Element[] = [];

  constructor(private callback: ResizeObserverCallback) {
    FakeResizeObserver.instances.push(this);
  }

  observe(element: Element) {
    this.observed.push(element);
  }

  unobserve() {}

  disconnect() {
    this.observed = [];
  }

  // A real observer says nothing about nodes that left the document.
  static resize() {
    for (const observer of FakeResizeObserver.instances) {
      if (observer.observed.some((element) => element.isConnected)) {
        observer.callback([], observer as unknown as ResizeObserver);
      }
    }
  }
}

function stubWidth(property: string, read: () => number) {
  return vi
    .spyOn(HTMLElement.prototype, property as "clientWidth", "get")
    .mockImplementation(read);
}

beforeEach(() => {
  FakeResizeObserver.instances = [];
  vi.stubGlobal("ResizeObserver", FakeResizeObserver);
  stubWidth("scrollWidth", () => HEAD_WIDTH);
  stubWidth("offsetWidth", () => TAIL_WIDTH);
  stubWidth("clientWidth", () => rowWidth);
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

it("drops the ellipsis when only the container grows and the name fits again", () => {
  rowWidth = 100;
  render(<OverflowText value="quarterly-report-final.png" overflow="middle" />);
  expect(screen.getByText("…")).toBeDefined();

  // No window resize: only the row around the name got wider.
  rowWidth = HEAD_WIDTH + TAIL_WIDTH;
  act(() => FakeResizeObserver.resize());

  expect(screen.queryByText("…")).toBeNull();
});

it("shows the ellipsis when only the container shrinks", () => {
  rowWidth = HEAD_WIDTH + TAIL_WIDTH;
  render(<OverflowText value="quarterly-report-final.png" overflow="middle" />);
  expect(screen.queryByText("…")).toBeNull();

  rowWidth = 100;
  act(() => FakeResizeObserver.resize());

  expect(screen.getByText("…")).toBeDefined();
});

it("does not read a one-pixel rounding difference as a cut", () => {
  rowWidth = HEAD_WIDTH + TAIL_WIDTH - 1;
  render(<OverflowText value="quarterly-report-final.png" overflow="middle" />);

  expect(screen.queryByText("…")).toBeNull();
});

it("reads a one-pixel overflow as a cut for a name too short to split", () => {
  rowWidth = HEAD_WIDTH - 1;
  const { container } = render(
    <OverflowText value="a.png" overflow="middle" />,
  );

  expect(
    container
      .querySelector('[data-slot="overflow-text"]')
      ?.getAttribute("data-truncated"),
  ).toBe("true");
});

it("hides the drawn pieces from screen readers once the name is cut", () => {
  rowWidth = 100;
  const { container } = render(
    <OverflowText value="quarterly-report-final.png" overflow="middle" />,
  );

  const ellipsis = screen.getByText("…");
  expect(ellipsis.closest('[aria-hidden="true"]')).not.toBeNull();
  expect(container.querySelector(".sr-only")?.textContent).toBe(
    "quarterly-report-final.png",
  );
});
