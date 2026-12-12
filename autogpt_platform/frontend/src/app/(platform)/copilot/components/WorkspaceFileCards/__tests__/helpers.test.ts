import type { UIMessage } from "ai";
import { describe, expect, it } from "vitest";
import { getSessionActivity } from "../helpers";

function runAgentReply(output: Record<string, unknown>): UIMessage[] {
  return [
    {
      id: "m1",
      role: "assistant",
      parts: [
        {
          type: "tool-run_agent",
          toolCallId: "call-1",
          state: "output-available",
          input: {
            library_agent_id: "lib-1",
            schedule_name: "Morning digest",
            cron: "0 8 * * *",
            timezone: "Europe/London",
          },
          output,
        },
      ],
    } as unknown as UIMessage,
  ];
}

describe("getSessionActivity", () => {
  it.each([
    [
      "its schedule reply",
      {
        type: "schedule_created",
        schedule_id: "sched-1",
        name: "Morning digest",
        graph_name: "Daily Digest",
        next_run_time: "2026-08-21T08:00:00+01:00",
        cron: "0 8 * * *",
        timezone: "Europe/London",
        message: "Workflow 'Daily Digest' scheduled successfully.",
      },
    ],
    [
      "the run reply a chat saved before schedules had their own",
      {
        type: "execution_started",
        execution_id: "sched-1",
        graph_name: "Daily Digest",
        status: "SCHEDULED",
      },
    ],
  ])("lists a run_agent schedule from %s as a schedule", (_, output) => {
    const { runs, schedules } = getSessionActivity(runAgentReply(output));

    expect(runs).toEqual([]);
    expect(schedules).toEqual([
      expect.objectContaining({
        scheduleId: "sched-1",
        name: "Morning digest",
        detail: "Runs Daily Digest",
        cron: "0 8 * * *",
        timezone: "Europe/London",
      }),
    ]);
  });
});
