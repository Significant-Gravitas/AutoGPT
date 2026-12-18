import { getGetV2GetLibraryAgentResponseMock } from "@/app/api/__generated__/endpoints/library/library.msw";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { render, screen } from "@/tests/integrations/test-utils";
import { expect, test } from "vitest";
import { ScheduleListItem } from "./ScheduleListItem";

test("marks a schedule that is skipping runs until the notice clears", () => {
  const agent = getGetV2GetLibraryAgentResponseMock();
  const schedule: GraphExecutionJobInfo = {
    id: "morning",
    name: "Morning digest",
    graph_id: agent.graph_id,
    graph_version: agent.graph_version,
    user_id: "owner",
    input_data: {},
    next_run_time: "2026-11-29T09:00:00Z",
    cron: "0 9 * * *",
    skipped_runs: { problem: "inputs_invalid", since: new Date() },
  };

  const { rerender } = render(
    <ScheduleListItem schedule={schedule} agent={agent} />,
  );
  expect(screen.getByText("Skipping runs")).toBeDefined();
  expect(screen.getByText(schedule.name)).toBeDefined();

  rerender(
    <ScheduleListItem
      schedule={{ ...schedule, skipped_runs: null }}
      agent={agent}
    />,
  );
  expect(screen.queryByText("Skipping runs")).toBeNull();
  expect(screen.getByText(schedule.name)).toBeDefined();
});
