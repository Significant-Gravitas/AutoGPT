import { renderHook } from "@testing-library/react";
import { expect, it, vi } from "vitest";

import { useOrgTeamStore } from "../store";
import { useOrganizationNavigation } from "../useOrganizationNavigation";

// The shared setup ends a switch its test left under way. Left running, it
// watches the page for up to 30 s, past the file's window, and fails the
// whole run. The two tests go together, in this order.

const replace = vi.hoisted(() => vi.fn());
vi.mock("next/navigation", () => ({ useRouter: () => ({ replace }) }));

it("leaves a switch under way", () => {
  useOrgTeamStore.setState({ activeOrgID: "personal" });
  const { result } = renderHook(useOrganizationNavigation);

  void result.current.openOrganization("acme");

  expect(replace).toHaveBeenCalledTimes(1);
  expect(useOrgTeamStore.getState().leavingPath).not.toBeNull();
});

it("finds nothing of it still running in the next test", async () => {
  replace.mockClear();

  // A switch still under way takes this for the page's own write, and goes to
  // Home again.
  window.history.replaceState({ written: true }, "");
  await new Promise((resolve) => setTimeout(resolve, 300));

  expect(replace).not.toHaveBeenCalled();
});
