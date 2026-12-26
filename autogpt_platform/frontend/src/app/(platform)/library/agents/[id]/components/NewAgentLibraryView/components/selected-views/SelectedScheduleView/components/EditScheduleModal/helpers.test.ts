import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { describe, expect, test } from "vitest";
import { buildCron, formFromSchedule } from "./helpers";

function formFor(cron: string) {
  return formFromSchedule({
    id: "sched-1",
    name: "Weekdays",
    cron,
  } as unknown as GraphExecutionJobInfo);
}

describe("formFromSchedule", () => {
  test("a weekday range stays editable as its days", () => {
    const form = formFor("0 8 * * 1-5");
    expect(form.canEditTiming).toBe(true);
    expect(form.repeat).toBe("weekly");
    expect(form.selectedDays).toEqual(["1", "2", "3", "4", "5"]);
    expect(form.time).toBe("08:00");
    expect(buildCron(form)).toBe("0 8 * * 1,2,3,4,5");
  });

  test("ranges and single days mix without repeating a day", () => {
    const form = formFor("30 7 * * 0,2-3,3");
    expect(form.selectedDays).toEqual(["0", "2", "3"]);
  });

  test.each(["5-1", "1-7", "1-5/2", "MON-FRI"])(
    "a day field of %s keeps the timing read-only",
    (days) => {
      expect(formFor(`0 8 * * ${days}`).canEditTiming).toBe(false);
    },
  );
});
