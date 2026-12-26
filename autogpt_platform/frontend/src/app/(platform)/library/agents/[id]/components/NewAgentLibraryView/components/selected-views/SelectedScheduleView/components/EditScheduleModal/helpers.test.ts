import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { describe, expect, test } from "vitest";
import { buildCron, cronToSave, formFromSchedule } from "./helpers";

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

describe("cronToSave", () => {
  test("a timing the user didn't touch is not sent, so a rename keeps the stored one", () => {
    const opened = formFor("0 8 * * 1-5");
    expect(cronToSave({ ...opened, name: "Renamed" }, false)).toBeUndefined();
  });

  test("a timing the user set is sent, even when it matches the opened one", () => {
    const opened = formFor("0 8 * * 1-5");
    expect(cronToSave({ ...opened, time: "09:30" }, true)).toBe(
      "30 9 * * 1,2,3,4,5",
    );
    expect(cronToSave(opened, true)).toBe("0 8 * * 1,2,3,4,5");
  });

  test("a timing the form can't express is never sent", () => {
    const opened = formFor("*/45 * * * *");
    expect(cronToSave(opened, true)).toBeUndefined();
  });
});
