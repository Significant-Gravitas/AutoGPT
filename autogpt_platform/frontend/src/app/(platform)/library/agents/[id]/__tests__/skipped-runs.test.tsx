import { getGetV1GetUserTimezoneMockHandler } from "@/app/api/__generated__/endpoints/auth/auth.msw";
import { getGetV2GetLibraryAgentResponseMock } from "@/app/api/__generated__/endpoints/library/library.msw";
import { getGetV1ListExecutionSchedulesForAGraphMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { server } from "@/mocks/mock-server";
import { render, screen } from "@/tests/integrations/test-utils";
import { describe, expect, test } from "vitest";
import { SelectedScheduleView } from "../components/NewAgentLibraryView/components/selected-views/SelectedScheduleView/SelectedScheduleView";

// A schedule whose runs fail the workflow's checks is kept, and each run is
// skipped (#17245). Its view says why, and what to do about it.

function showSchedule(skippedRuns: unknown, expertId: string | null = null) {
  const agent = getGetV2GetLibraryAgentResponseMock({
    id: "agent-id",
    graph_id: "graph-id",
    graph_version: 1,
    name: "Daily digest",
    input_schema: { properties: {} },
    credentials_input_schema: { properties: {} },
  });
  server.use(
    getGetV1GetUserTimezoneMockHandler({ timezone: "America/New_York" }),
    getGetV1ListExecutionSchedulesForAGraphMockHandler([
      {
        id: "schedule-id",
        name: "Morning run",
        user_id: "user-id",
        graph_id: "graph-id",
        graph_version: 1,
        cron: "0 9 * * *",
        timezone: "UTC",
        next_run_time: "2026-11-29T09:00:00Z",
        input_data: {},
        input_credentials: {},
        expert_id: expertId,
        // As the backend sent it, which may name a problem this page doesn't.
        skipped_runs: skippedRuns as GraphExecutionJobInfo["skipped_runs"],
      },
    ]),
  );
  render(<SelectedScheduleView agent={agent} scheduleId="schedule-id" />);
}

describe("a schedule that skips its runs", () => {
  test.each([
    [
      "key_removed",
      "The key it used was removed. Edit the schedule and choose another key.",
    ],
    [
      "key_unusable",
      "It can’t use one of its keys. Edit the schedule and choose a key that works.",
    ],
    [
      "inputs_invalid",
      "Its inputs no longer pass the workflow’s checks. Schedule the workflow again with inputs that do, then delete this schedule.",
    ],
    [
      "step_disabled",
      "One of its steps is switched off. It runs again once its switched-off steps are back on. To run it sooner, replace them and make a new schedule, then delete this one.",
    ],
  ])("says why for %s, and since when", async (problem, text) => {
    showSchedule(view(problem));

    expect(
      await screen.findByText("This schedule is skipping its runs"),
    ).toBeDefined();
    expect(screen.getByText(text)).toBeDefined();
    // In the viewer's zone, named as the Next run section names it.
    expect(
      await screen.findByText(
        /^Skipping since November 28, 2026 at 04:00 • New York \(/,
      ),
    ).toBeDefined();
  });

  // Edit Schedule offers no keys on a schedule that runs for an expert.
  test.each([
    [
      "key_removed",
      "The key it used was removed. Schedule the workflow again with another key, then delete this schedule.",
    ],
    [
      "key_unusable",
      "It can’t use one of its keys. Schedule the workflow again with a key that works, then delete this schedule.",
    ],
    [
      "inputs_invalid",
      "Its inputs no longer pass the workflow’s checks. Schedule the workflow again with inputs that do, then delete this schedule.",
    ],
  ])(
    "an expert's schedule is fixed with a new one for %s",
    async (problem, text) => {
      showSchedule(view(problem), "expert-id");

      expect(await screen.findByText(text)).toBeDefined();
    },
  );

  test.each([
    [
      { problem: "not_shared", team: "Sales", from_team: "Platform" },
      "This workflow is no longer shared with Sales. The schedule is kept and skips each run until Sales can run it again: ask a team admin of Platform, or delete the schedule.",
    ],
    [
      { problem: "only_to_view", team: "Sales", from_person: "Lee" },
      "Sales can only view this workflow now. The schedule is kept and skips each run until Sales can run it again: ask Lee, or delete the schedule.",
    ],
    [
      { problem: "only_to_view", team: "Sales" },
      "Sales can only view this workflow now. The schedule is kept and skips each run until Sales can run it again: ask whoever shares it, or delete the schedule.",
    ],
  ])("says that the share ended, and whom to ask", async (ended, text) => {
    showSchedule({ ...view(ended.problem), ended_share: ended });

    expect(await screen.findByText(text)).toBeDefined();
  });

  // The backend is deployed apart from this page and can name one first.
  test("a problem this page has no copy for still shows, and so does the schedule", async () => {
    showSchedule(view("a_problem_named_later"));

    expect(
      await screen.findByText(
        "Its runs fail the workflow’s checks. Schedule the workflow again, then delete this schedule.",
      ),
    ).toBeDefined();
    expect(screen.getByText("Next run")).toBeDefined();
  });

  // The backend sends no view for a schedule that runs, nor once a run has
  // started or its inputs or keys have changed.
  test("a schedule with no view to show shows no notice", async () => {
    showSchedule(null);

    expect(await screen.findByText("Next run")).toBeDefined();
    expect(screen.queryByText("This schedule is skipping its runs")).toBeNull();
  });
});

function view(problem: string) {
  return { problem, since: "2026-11-28T09:00:00Z" };
}
