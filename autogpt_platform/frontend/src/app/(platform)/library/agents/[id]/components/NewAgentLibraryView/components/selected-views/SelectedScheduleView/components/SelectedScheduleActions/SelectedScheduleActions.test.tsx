import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { getPatchV1UpdateExecutionScheduleMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { describe, expect, it, vi } from "vitest";

vi.mock("./useSelectedScheduleActions", () => ({
  useSelectedScheduleActions: () => ({
    openInBuilderHref: null,
    showDeleteDialog: false,
    setShowDeleteDialog: vi.fn(),
    handleDelete: vi.fn(),
    isDeleting: false,
    handleRunNow: vi.fn(),
    isRunning: false,
  }),
}));

vi.mock("../../../AgentActionsDropdown", () => ({
  AgentActionsDropdown: () => <div />,
}));

import { SelectedScheduleActions } from "./SelectedScheduleActions";

const agent = { graph_id: "graph-1" } as LibraryAgent;
const schedule = {
  id: "schedule-1",
  name: "Morning digest",
  graph_id: "graph-1",
  graph_version: 1,
  cron: "0 9 * * *",
} as GraphExecutionJobInfo;

function renderActions(canDelete: boolean) {
  // The shared render supplies the query client the owner's edit dialog needs.
  return render(
    <SelectedScheduleActions
      agent={agent}
      scheduleId={schedule.id}
      schedule={schedule}
      canDelete={canDelete}
    />,
  );
}

describe("SelectedScheduleActions", () => {
  it("hides delete when the viewer does not own the schedule", () => {
    renderActions(false);

    expect(
      screen.queryByRole("button", { name: "Delete schedule" }),
    ).toBeNull();
  });

  it("shows delete for the schedule owner", () => {
    renderActions(true);

    expect(screen.getByRole("button", { name: "Delete schedule" })).not.toBe(
      null,
    );
  });

  it("selecting another schedule drops the open draft, so Save edits only the shown schedule", async () => {
    const other = {
      ...schedule,
      id: "schedule-2",
      name: "Evening digest",
      cron: "30 18 * * *",
    } as GraphExecutionJobInfo;
    const saves: { scheduleId: unknown; body: unknown }[] = [];
    server.use(
      getPatchV1UpdateExecutionScheduleMockHandler(
        async ({ request, params }) => {
          saves.push({
            scheduleId: params.scheduleId,
            body: await request.json(),
          });
          return other;
        },
      ),
    );

    const { rerender } = renderActions(true);
    fireEvent.click(screen.getByRole("button", { name: "Edit schedule" }));
    fireEvent.change(await screen.findByLabelText("Name"), {
      target: { value: "Draft for the morning" },
    });
    fireEvent.change(screen.getByLabelText("At"), {
      target: { value: "07:30" },
    });

    rerender(
      <SelectedScheduleActions
        agent={agent}
        scheduleId={other.id}
        schedule={other}
        canDelete
      />,
    );
    expect(screen.queryByDisplayValue("Draft for the morning")).toBeNull();
    expect(screen.queryByDisplayValue("07:30")).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Edit schedule" }));
    expect(await screen.findByDisplayValue("Evening digest")).toBeDefined();
    fireEvent.click(screen.getByRole("button", { name: "Save" }));

    await waitFor(() => expect(saves).toHaveLength(1));
    expect(saves[0]).toEqual({
      scheduleId: "schedule-2",
      body: { name: "Evening digest" },
    });
  });
});
