import { cadenceText, routineRows } from "../routineHelpers";

const routine = {
  id: "r",
  title: "Digest",
  prompt: "Summarise.",
  crons: ["30 8 * * 1-5", "0 13 * * 1-5"],
  run_at: null,
  asks: [],
  enabled: true,
  customized: true,
};

describe("cadenceText", () => {
  it("says the common schedules in words", () => {
    expect(cadenceText({ crons: ["0 9 * * *"], run_at: null })).toMatch(/^Every day at 9:00/);
    expect(cadenceText(routine)).toMatch(/^Weekdays at 8:30.* and 1:00/);
    expect(cadenceText({ crons: ["0 17 * * 5"], run_at: null })).toMatch(/^Every Friday at 5:00/);
  });

  it("falls back for anything else", () => {
    expect(cadenceText({ crons: ["*/15 * * * *"], run_at: null })).toBe("On a custom schedule");
    expect(cadenceText({ crons: ["0 9 * * 1", "0 9 * * 3"], run_at: null })).toBe(
      "On a custom schedule",
    );
  });
});

describe("routineRows", () => {
  it("shows why a failure streak paused it before its next run", () => {
    const [row] = routineRows({
      routines: [routine],
      followups: [],
      paused: [{ schedule_key: "r", summary: "Paused: can't use GitHub" }],
    });
    expect(row.detail).toBe("Paused: can't use GitHub");
  });

  it("takes the soonest of its jobs as the next run", () => {
    const now = new Date(2026, 11, 15, 7, 0);
    const [row] = routineRows({
      routines: [routine],
      followups: [
        { id: "b", name: "Digest", next_run_time: new Date(2026, 11, 15, 13).toISOString(), routine_id: "r" },
        { id: "a", name: "Digest", next_run_time: new Date(2026, 11, 15, 8, 30).toISOString(), routine_id: "r" },
        { id: "c", name: "Other", next_run_time: new Date(2026, 11, 15, 7, 30).toISOString(), routine_id: "x" },
      ],
      paused: [],
      now,
    });
    expect(row.detail).toMatch(/^Next: today 8:30/);
  });
});
