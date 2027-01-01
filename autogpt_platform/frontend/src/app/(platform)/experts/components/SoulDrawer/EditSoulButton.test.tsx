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

it.each([
  ["says on hover that text waits", true],
  ["says nothing on hover while none does", false],
])("%s", async (_, isWaiting) => {
  render(<EditSoulButton isWaiting={isWaiting} onClick={() => {}} />);
  fireEvent.pointerMove(screen.getByRole("button", { name: /^Edit Soul/ }));
  await act(() => vi.advanceTimersByTimeAsync(1_000));
  expect(screen.queryByRole("tooltip")?.textContent ?? null).toBe(
    isWaiting ? "Edit Soul. Your changes aren't saved yet." : null,
  );
});
