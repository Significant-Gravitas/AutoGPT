import { describe, expect, it } from "vitest";
import { runToFollow } from "../helpers";

describe("runToFollow", () => {
  it.each([
    [
      { type: "execution_started", execution_id: "run-1", status: "QUEUED" },
      "run-1",
    ],
    [{ type: "agent_output", execution: { execution_id: "run-2" } }, "run-2"],
    [
      {
        type: "execution_started",
        execution_id: "sched-1",
        status: "SCHEDULED",
      },
      null,
    ],
    [{ type: "schedule_created", schedule_id: "sched-2" }, null],
    [{ type: "execution_started", execution_id: "../run" }, null],
  ])("follows only a run the reply started: %o", (output, expected) => {
    expect(runToFollow(output)).toBe(expected);
  });
});
