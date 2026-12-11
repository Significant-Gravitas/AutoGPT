import { useOrgTeamStore } from "@/services/org-team/store";
import { render, screen } from "@/tests/integrations/test-utils";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { CronSchedulerDialog } from "./CronSchedulerDialog";

// happy-dom can't render Radix Dialog portals — mock the molecule so the open
// dialog's body renders inline.
function MockDialog({
  children,
  controlled,
}: {
  children: ReactNode;
  controlled?: { isOpen: boolean };
}) {
  if (controlled && !controlled.isOpen) return null;
  return <div role="dialog">{children}</div>;
}
function MockDialogContent({ children }: { children: ReactNode }) {
  return <>{children}</>;
}
MockDialog.Content = MockDialogContent;
vi.mock("@/components/molecules/Dialog/Dialog", () => ({ Dialog: MockDialog }));

const selection = vi.hoisted(() => ({ hasTeams: false }));

vi.mock("./useCronSchedulerDialog", () => ({
  useCronSchedulerDialog: () => ({
    setCronExpression: vi.fn(),
    userTimezone: "UTC",
    timezoneDisplay: "UTC",
    handleCreateSchedule: vi.fn(),
    scheduleName: "",
    setScheduleName: vi.fn(),
    scheduleNameError: "",
    isCreatingSchedule: false,
    teamId: null,
    setTeamId: vi.fn(),
    hasTeams: selection.hasTeams,
    isReady: true,
  }),
}));

function renderDialog() {
  return render(
    <CronSchedulerDialog open setOpen={vi.fn()} inputs={{}} credentials={{}} />,
  );
}

describe("CronSchedulerDialog team picker", () => {
  beforeEach(() => {
    // A team organization with teams, so a picker reading the store would
    // show unless the dialog leaves it out.
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
    useOrgTeamStore.setState({
      activeOrgID: "org-1",
      activeTeamID: null,
      orgs: [
        {
          id: "org-1",
          name: "Acme",
          slug: "acme",
          avatarUrl: null,
          isPersonal: false,
          memberCount: 3,
        },
      ],
      teams: [
        {
          id: "team-a",
          name: "Growth",
          slug: "growth",
          isDefault: false,
          joinPolicy: "OPEN",
          orgId: "org-1",
        },
      ],
      isLoaded: true,
    });
  });

  afterEach(() => {
    delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
  });

  it("shows no team choice for a saved workflow, whose schedule goes to its team", () => {
    selection.hasTeams = false;
    renderDialog();

    expect(screen.getByRole("dialog")).toBeDefined();
    expect(screen.queryByRole("combobox", { name: "Team" })).toBeNull();
  });

  it("offers the team choice when the schedule's team is open to pick", () => {
    selection.hasTeams = true;
    renderDialog();

    expect(screen.getByRole("combobox", { name: "Team" })).toBeDefined();
  });
});
