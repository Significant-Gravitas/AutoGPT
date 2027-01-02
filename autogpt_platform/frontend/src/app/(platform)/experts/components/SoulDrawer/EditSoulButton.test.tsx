import { fireEvent, render, screen } from "@/tests/integrations/test-utils";
import { act } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { EditSoulButton } from "./EditSoulButton";

beforeEach(() => {
  vi.useFakeTimers();
});

afterEach(() => {
  vi.useRealTimers();
});

const WAITING = "Edit Soul. Your changes aren't saved yet.";

it.each([
  ["says on hover that text waits", { isWaiting: true }, [WAITING]],
  ["says nothing on hover while none does", { isWaiting: false }, []],
  ["says it once on a card", { isWaiting: true, isOnCard: true }, [WAITING]],
  [
    "names itself on a card",
    { isWaiting: false, isOnCard: true },
    ["Edit Soul"],
  ],
])("%s", async (_, props, says) => {
  render(<EditSoulButton {...props} onClick={() => {}} />);
  fireEvent.pointerMove(screen.getByRole("button", { name: /^Edit Soul/ }));
  await act(() => vi.advanceTimersByTimeAsync(1_000));
  expect(
    screen.queryAllByRole("tooltip").map(({ textContent }) => textContent),
  ).toEqual(says);
});

it("doesn't say it by itself once text waits after a click", async () => {
  const { rerender } = render(
    <EditSoulButton isWaiting={false} onClick={() => {}} />,
  );
  const button = screen.getByRole("button", { name: "Edit Soul" });
  fireEvent.pointerMove(button);
  await act(() => vi.advanceTimersByTimeAsync(1_000));
  fireEvent.pointerDown(button);
  fireEvent.click(button);
  fireEvent.pointerLeave(button.parentElement!);
  // The panel was open, and closed with its X.
  rerender(<EditSoulButton isWaiting onClick={() => {}} />);
  await act(() => vi.advanceTimersByTimeAsync(1_000));
  expect(screen.queryByRole("tooltip")).toBeNull();

  fireEvent.pointerMove(screen.getByRole("button", { name: WAITING }));
  await act(() => vi.advanceTimersByTimeAsync(1_000));
  expect(screen.getByRole("tooltip").textContent).toBe(WAITING);
});
