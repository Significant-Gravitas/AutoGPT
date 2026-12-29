import { useOrgTeamStore } from "@/services/org-team/store";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import { render, screen } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import type { ReactNode } from "react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { AccountMenuHeader } from "../AccountMenuHeader";

// Nothing is laid out here, so this checks the side the switcher asks for.
vi.mock("@/components/molecules/Popover/Popover", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/components/molecules/Popover/Popover")
  >()),
  PopoverContent: ({
    side,
    children,
  }: {
    side?: string;
    children: ReactNode;
  }) => (
    <div data-testid="switcher" data-side={side}>
      {children}
    </div>
  ),
}));

const DESKTOP_WIDTH = window.innerWidth;

beforeEach(() => {
  process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
  useOrgTeamStore.setState({
    activeOrgID: ACME.id,
    orgs: [PERSONAL, ACME],
    isLoaded: true,
  });
});

afterEach(() => {
  delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
  window.innerWidth = DESKTOP_WIDTH;
  useOrgTeamStore.setState({ activeOrgID: null, orgs: [], isLoaded: false });
});

test.each([
  [390, "bottom"],
  [402, "bottom"],
  [1440, "right"],
])(
  "at %ipx the organization switcher opens where the screen has room",
  async (width, side) => {
    window.innerWidth = width;
    render(
      <AccountMenuHeader
        hasOrgList
        userName="Jane"
        userEmail="jane@acme.test"
      />,
    );
    await userEvent.click(
      await screen.findByTestId("account-menu-org-trigger"),
    );

    expect((await screen.findByTestId("switcher")).dataset.side).toBe(side);
    expect(await screen.findByRole("button", { name: /Acme$/ })).toBeDefined();
  },
);
