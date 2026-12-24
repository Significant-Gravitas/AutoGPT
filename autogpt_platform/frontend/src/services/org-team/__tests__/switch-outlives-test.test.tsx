import { renderHook } from "@testing-library/react";
import { afterAll, beforeAll, expect, it, vi } from "vitest";

import { stopWithPendingOpen } from "../pending-open";
import { useOrgTeamStore } from "../store";
import { useOrganizationNavigation } from "../useOrganizationNavigation";

// The shared setup ends a switch its test left under way. Left running, it
// watches the page for up to 30 s, past the file's window, and fails the
// whole run. The first two tests go together, in this order.

const replace = vi.hoisted(() => vi.fn());
vi.mock("next/navigation", () => ({ useRouter: () => ({ replace }) }));

beforeAll(() => {
  vi.useFakeTimers();
});
afterAll(() => {
  vi.useRealTimers();
});

it("leaves a switch under way", async () => {
  useOrgTeamStore.setState({ activeOrgID: "personal" });
  const { result } = renderHook(useOrganizationNavigation);

  void result.current.openOrganization("acme");
  await vi.advanceTimersByTimeAsync(0);

  expect(replace).toHaveBeenCalledTimes(1);
  expect(useOrgTeamStore.getState().leavingPath).not.toBeNull();
  expect(vi.getTimerCount()).toBeGreaterThan(0);
});

it("finds its watch on the page stopped in the next test", async () => {
  expect(vi.getTimerCount()).toBe(0);

  replace.mockClear();
  // A switch still under way takes this for the page's own write, and goes to
  // Home again.
  window.history.replaceState({ written: true }, "");
  await vi.advanceTimersByTimeAsync(300);
  expect(replace).not.toHaveBeenCalled();
});

it("stops one watch when another takes its place", () => {
  const first = vi.fn();
  const second = vi.fn();

  stopWithPendingOpen(first);
  stopWithPendingOpen(second);

  expect(first).toHaveBeenCalledTimes(1);
  expect(second).not.toHaveBeenCalled();
});
