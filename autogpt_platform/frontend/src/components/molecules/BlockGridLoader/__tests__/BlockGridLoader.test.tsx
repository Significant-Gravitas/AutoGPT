import { act, render, screen } from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { BlockGridLoader } from "../BlockGridLoader";
import { GRID_SIZE, gridBlocks } from "../helpers";

// The exit animation runs on animation frames, which fake timers hold still,
// so the outgoing line would never leave.
vi.mock("@/components/atoms/SwapFade/SwapFade", () => ({
  SwapFade: function SwapFade({ children }: { children: React.ReactNode }) {
    return <div>{children}</div>;
  },
}));

const STEPS = ["Reading the notes", "Setting things up", "Writing a message"];
const STEP_MS = 2400;

describe("BlockGridLoader", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  test("walks through its steps and rests on the last one", () => {
    render(<BlockGridLoader title="Getting Maria ready" steps={STEPS} />);

    const status = screen.getByRole("status");
    expect(status.textContent).toContain("Getting Maria ready");
    expect(status.textContent).toContain(STEPS[0]);

    act(() => vi.advanceTimersByTime(STEP_MS));
    expect(status.textContent).toContain(STEPS[1]);

    act(() => vi.advanceTimersByTime(STEP_MS));
    expect(status.textContent).toContain(STEPS[2]);

    act(() => vi.advanceTimersByTime(STEP_MS * 5));
    expect(status.textContent).toContain(STEPS[2]);
    expect(vi.getTimerCount()).toBe(0);
  });

  test("shows the title alone when there are no steps", () => {
    render(<BlockGridLoader title="Creating Maria" />);

    expect(screen.getByRole("status").textContent).toBe("Creating Maria");
    expect(vi.getTimerCount()).toBe(0);
  });
});

describe("gridBlocks", () => {
  test("lays out a full grid, furthest slab first", () => {
    const blocks = gridBlocks();

    expect(blocks).toHaveLength(GRID_SIZE * GRID_SIZE);
    expect(new Set(blocks.map((block) => block.key)).size).toBe(blocks.length);
    const tops = blocks.map((block) => block.top);
    expect(tops).toEqual([...tops].sort((a, b) => a - b));
  });

  test("starts every slab part-way through the wave, later towards the near corner", () => {
    const blocks = gridBlocks();
    const delayOf = (key: string) =>
      blocks.find((block) => block.key === key)?.delayMs ?? 0;

    expect(blocks.every((block) => block.delayMs <= 0)).toBe(true);
    expect(delayOf("0-0")).toBeLessThan(delayOf("2-2"));
    expect(delayOf("2-2")).toBeLessThan(delayOf("4-4"));
    expect(delayOf("1-3")).toBe(delayOf("3-1"));
  });
});
