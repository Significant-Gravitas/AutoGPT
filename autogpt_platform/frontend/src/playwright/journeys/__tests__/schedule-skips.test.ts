// @vitest-environment node
import type { APIResponse, Page } from "@playwright/test";
import { describe, expect, it } from "vitest";
import type { ListedRun } from "../credentials";
import { type ListedSchedule, waitForTheFireOutcome } from "../schedule-skips";

// waitForTheFireOutcome against a fake schedules and runs API: each step is
// what the two lists answer, and the fake moves to the next step after each
// read of the schedules, so the runs read that follows sees the next step.

const GRAPH = { graphID: "graph-1" };
const SCHEDULE_ID = "schedule-1";
const QUICK = { timeout: 1_000, interval: 5 };
const NOTICE = { problem: "out_of_credits", since: "2026-11-30T06:00:00Z" };
const RUN: ListedRun = { id: "run-1", status: "FAILED" };

interface Step {
  schedules: ListedSchedule[];
  runs: ListedRun[];
}

function schedule(notice: typeof NOTICE | null = null): ListedSchedule {
  return {
    id: SCHEDULE_ID,
    name: "Unpaid schedule",
    cron: "* * * * *",
    next_run_time: "2026-11-30T06:01:00+00:00",
    input_credentials: {},
    skipped_runs: notice,
  };
}

// The steps in order; the last one stands from then on.
function fakeListing(steps: Step[]) {
  let at = 0;
  const reads = { schedules: 0 };
  function answer(body: unknown) {
    return {
      ok: () => true,
      status: () => 200,
      json: async () => body,
    } as unknown as APIResponse;
  }
  const page = {
    request: {
      async get(url: string) {
        const step = steps[Math.min(at, steps.length - 1)];
        if (url.endsWith(`/graphs/${GRAPH.graphID}/executions`)) {
          return answer({ executions: step.runs });
        }
        if (url.endsWith(`/graphs/${GRAPH.graphID}/schedules`)) {
          reads.schedules += 1;
          at += 1;
          return answer(step.schedules);
        }
        throw new Error(`the fake has no answer for ${url}`);
      },
    },
  } as unknown as Page;
  return { page, reads };
}

describe("waitForTheFireOutcome", () => {
  it("waits on past a look that doesn't find the schedule, for the notice its fire leaves", async () => {
    const { page, reads } = fakeListing([
      { schedules: [], runs: [] },
      { schedules: [schedule()], runs: [] },
      { schedules: [schedule(NOTICE)], runs: [] },
    ]);

    const outcome = await waitForTheFireOutcome(
      page,
      GRAPH,
      SCHEDULE_ID,
      QUICK,
    );

    expect(outcome).toEqual({ runs: [], notice: NOTICE });
    expect(reads.schedules).toBe(3);
  });

  it("fails, saying so, when the schedule stays unlisted until the deadline", async () => {
    const { page } = fakeListing([{ schedules: [], runs: [] }]);

    await expect(
      waitForTheFireOutcome(page, GRAPH, SCHEDULE_ID, {
        timeout: 200,
        interval: 5,
      }),
    ).rejects.toThrow(
      `schedule ${SCHEDULE_ID} not listed while waiting for its fire`,
    );
  });

  it("ends the wait on the run the fire adds", async () => {
    const { page } = fakeListing([
      { schedules: [schedule()], runs: [] },
      { schedules: [schedule()], runs: [RUN] },
    ]);

    const outcome = await waitForTheFireOutcome(
      page,
      GRAPH,
      SCHEDULE_ID,
      QUICK,
    );

    expect(outcome).toEqual({ runs: [RUN], notice: null });
  });

  it("reads the runs again after the notice, so a run added before it showed is listed", async () => {
    const { page } = fakeListing([
      { schedules: [schedule(NOTICE)], runs: [] },
      { schedules: [schedule(NOTICE)], runs: [RUN] },
    ]);

    const outcome = await waitForTheFireOutcome(
      page,
      GRAPH,
      SCHEDULE_ID,
      QUICK,
    );

    expect(outcome).toEqual({ runs: [RUN], notice: NOTICE });
  });

  it("fails with its own message, not the unlisted one, when the fire shows nothing", async () => {
    const { page } = fakeListing([{ schedules: [schedule()], runs: [] }]);

    const failure = await waitForTheFireOutcome(page, GRAPH, SCHEDULE_ID, {
      timeout: 200,
      interval: 5,
    }).then(
      () => null,
      (error: unknown) => String(error),
    );

    expect(failure).not.toBeNull();
    expect(failure).not.toContain("not listed");
  });
});
