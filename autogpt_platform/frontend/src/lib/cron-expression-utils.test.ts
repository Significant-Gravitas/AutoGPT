import { describe, expect, it } from "vitest";

import {
  type CustomIntervalUnit,
  describeCronExactly,
  expandWeekDays,
  getCustomIntervalError,
  humanizeCronExpression,
  isCronFrequency,
  isSupportedCronExpression,
  makeCronExpression,
  parseCustomInterval,
  safeHumanizeCronExpression,
} from "./cron-expression-utils";

describe("isCronFrequency", () => {
  it.each([
    "every minute",
    "hourly",
    "daily",
    "weekly",
    "monthly",
    "yearly",
    "custom",
  ])("accepts %s", (value) => {
    expect(isCronFrequency(value)).toBe(true);
  });

  it.each(["", "Hourly", "every 2 hours"])("rejects %j", (value) => {
    expect(isCronFrequency(value)).toBe(false);
  });
});

describe("humanizeCronExpression", () => {
  it.each([
    ["*/1", "Every minute"],
    ["45-45/1", "At minute 45 of every hour"],
    ["*/15", "Every 15 minutes"],
    ["*/45", "At minutes 00 and 45 of every hour"],
    ["*/25", "At minutes 00, 25, and 50 of every hour"],
    ["5-40/15", "At minutes 05, 20, and 35 of every hour"],
    ["*/45,15", "At minutes 00, 15, and 45 of every hour"],
  ])("describes the actual minute positions for %s", (minute, label) => {
    expect(humanizeCronExpression(`${minute} * * * *`)).toBe(label);
  });

  it.each([
    ["0 */6 * * *", "Every 6 hours"],
    ["0 */8 * * *", "Every 8 hours"],
    ["0 */12 * * *", "Every 12 hours"],
  ])("labels hour steps that divide the day evenly: %s", (cron, label) => {
    expect(humanizeCronExpression(cron)).toBe(label);
  });

  it.each(["0 */5 * * *", "0 0-23/5 * * *"])(
    "shows hour steps with a short gap at midnight as written: %s",
    (cron) => {
      expect(humanizeCronExpression(cron)).toBe(`Cron Expression: ${cron}`);
    },
  );

  it.each(["0 9 */5 * *", "15 9 */2 * *"])(
    "shows day steps that restart each month as written: %s",
    (cron) => {
      expect(humanizeCronExpression(cron)).toBe(`Cron Expression: ${cron}`);
    },
  );

  it("keeps the label for a one-day step", () => {
    expect(humanizeCronExpression("0 9 */1 * *")).toBe("Every 1 days at 09:00");
  });

  it("renders comma-separated weekdays", () => {
    expect(humanizeCronExpression("0 9 * * 1,3,5")).toBe(
      "Every Monday, Wednesday, Friday at 09:00",
    );
  });

  it("renders weekday ranges (e.g. Mon-Fri) instead of Unknown(NaN)", () => {
    expect(humanizeCronExpression("0 9 * * 1-5")).toBe(
      "Every Monday, Tuesday, Wednesday, Thursday, Friday at 09:00",
    );
  });

  it("renders mixed ranges and lists", () => {
    expect(humanizeCronExpression("30 8 * * 1-3,5")).toBe(
      "Every Monday, Tuesday, Wednesday, Friday at 08:30",
    );
  });

  it.each([
    ["Mon-Wed,Fri", "Monday, Tuesday, Wednesday, Friday"],
    ["5-1", "Sunday, Monday, Friday, Saturday"],
    ["1/2", "Monday, Wednesday, Friday"],
    ["7/2", "Sunday"],
    ["fri-mon", "Sunday, Monday, Friday, Saturday"],
    ["sun,7", "Sunday"],
  ])("renders weekdays from %s", (field, days) => {
    expect(humanizeCronExpression(`0 9 * * ${field}`)).toBe(
      `Every ${days} at 09:00`,
    );
  });

  it.each([
    ["mon-fri/2", "Monday, Wednesday, Friday"],
    ["2,MON-FRI/2", "Monday, Tuesday, Wednesday, Friday"],
    ["fri-mon/2", "Sunday, Friday"],
    ["2,mon-fri/9007199254740993", "Monday, Tuesday"],
    ["2,?/2", "Sunday, Tuesday, Thursday, Saturday"],
    ["?/2", "Sunday, Tuesday, Thursday, Saturday"],
    ["1,?", "Sunday, Monday, Tuesday, Wednesday, Thursday, Friday, Saturday"],
  ])("accepts and describes named weekday steps for %s", (weekday, label) => {
    const cron = `0 9 * * ${weekday}`;
    expect(isSupportedCronExpression(cron)).toBe(true);
    expect(humanizeCronExpression(cron)).toBe(`Every ${label} at 09:00`);
  });

  it.each(["mon-fri/0", "xxx-fri/2", "mon-fri/2/2"])(
    "rejects malformed weekday steps for %s",
    (weekday) => {
      expect(isSupportedCronExpression(`0 9 * * ${weekday}`)).toBe(false);
    },
  );

  // The Scheduler expands `?` only inside a list or with a step; APScheduler
  // refuses a lone `?` and `?` as either end of a range.
  it.each(["?", "?-3", "1-?", "?/0"])(
    "rejects weekday fields the Scheduler refuses for %s",
    (weekday) => {
      expect(isSupportedCronExpression(`0 9 * * ${weekday}`)).toBe(false);
    },
  );

  it("renders comma-separated months", () => {
    expect(humanizeCronExpression("0 12 1 1,6,12 *")).toBe(
      "Every year on the 1st day of January, June, December at 12:00",
    );
  });

  it("renders month ranges (e.g. Mar-May) without Unknown(NaN)", () => {
    expect(humanizeCronExpression("0 12 1 3-5 *")).toBe(
      "Every year on the 1st day of March, April, May at 12:00",
    );
  });

  it("renders a zero-padded first day of the month", () => {
    expect(humanizeCronExpression("0 9 01 1 *")).toBe(
      "Every year on the 1st day of January at 09:00",
    );
  });

  it.each(["0 9 15 1 *", "0 9 1,15 1 *"])(
    "preserves yearly schedules that include days other than the first: %s",
    (cron) => {
      expect(humanizeCronExpression(cron)).toBe(`Cron Expression: ${cron}`);
    },
  );
});

describe("humanizeCronExpression with several times a day", () => {
  it.each([
    ["0 9,17 * * *", "Every day at 09:00, 17:00"],
    ["0,30 9 * * 1", "Every Monday at 09:00, 09:30"],
    ["0 */6 * * 1", "Every Monday at 00:00, 06:00, 12:00, 18:00"],
    // Too many to name.
    ["0 * * * 1", "Cron Expression: 0 * * * 1"],
    ["0 9-17 * * *", "Cron Expression: 0 9-17 * * *"],
    ["* 9 * * *", "Cron Expression: * 9 * * *"],
  ])("says each or shows the cron: %s", (cron, said) => {
    expect(humanizeCronExpression(cron)).toBe(said);
  });
});

describe("humanizeCronExpression with fields out of range", () => {
  it.each([
    "0 9 * * 1-999999999",
    "0 9 1 1-999999999 *",
    "0 9 1-999999999 * *",
    "0 9 * * 1-9007199254740993",
    "0 9 * * 8",
    "0 9 1 0 *",
    "0 9 1 13 *",
    "60 9 * * *",
    "0 24 * * *",
    "0 9 32 * *",
    "*/0 * * * *",
    "*/99999999 * * * *",
    "0 */0 * * *",
    "0 9 */0 * *",
    "0 9 * * 1/0",
    "0 9 * * 1--3",
    "0 9 * * 1/2/3",
    "0 9 * * -1",
    "0 9 * * 1.5",
  ])("returns the raw expression for %s", (cron) => {
    expect(humanizeCronExpression(cron)).toBe(`Cron Expression: ${cron}`);
  });

  it("returns the raw expression for a huge range", () => {
    expect(safeHumanizeCronExpression("0 9 * * 0-999999999")).toBe(
      "Cron Expression: 0 9 * * 0-999999999",
    );
  });

  it("returns the raw expression for a long list of repeated values", () => {
    const cron = `0 9 * * ${Array(100_000).fill("0-7").join(",")}`;
    expect(humanizeCronExpression(cron)).toBe(`Cron Expression: ${cron}`);
  });

  it("names 7 as Sunday, once", () => {
    expect(humanizeCronExpression("0 9 * * 0,6,7")).toBe(
      "Every Sunday, Saturday at 09:00",
    );
  });

  it("expands stepped and ranged month days", () => {
    expect(humanizeCronExpression("0 9 1-3,10 * *")).toBe(
      "On day 1, 2, 3, 10 of every month at 09:00",
    );
  });
});

describe("humanizeCronExpression reads what the minute and hour fields select", () => {
  it.each([
    ["0-59 * * * *", "Every minute"],
    ["0-59 0-23 * * *", "Every minute"],
    ["* 12,* * * *", "Every minute"],
    ["0 12,* * * *", "Every hour at minute 0"],
    ["0 */1 * * *", "Every hour at minute 0"],
    ["0,15,30,45 * * * *", "Every 15 minutes"],
    ["0-59/20 * * * *", "Every 20 minutes"],
    ["0,30 * * * *", "Every 30 minutes"],
    ["0,20 * * * *", "At minutes 00 and 20 of every hour"],
    ["7 * * * *", "Every hour at minute 7"],
  ])("%s → %s", (cron, label) => {
    expect(humanizeCronExpression(cron)).toBe(label);
  });

  it.each([
    // Not a plain step of hours, so not "Every N hours".
    "0 12,*/5 * * *",
    "0 0-23/5 * * *",
    // A step of hours at another minute.
    "30 */5 * * *",
    // Too many minutes of every hour to name.
    "1-59 * * * *",
    "0-29 * * * *",
  ])("shows %s as written", (cron) => {
    expect(humanizeCronExpression(cron)).toBe(`Cron Expression: ${cron}`);
  });
});

describe("describeCronExactly", () => {
  it.each([
    [
      "0 8 * * 1-5",
      "Every Monday, Tuesday, Wednesday, Thursday, Friday at 08:00",
    ],
    ["0-59 * * * *", "Every minute"],
    ["0 9,17 * * *", "Every day at 09:00, 17:00"],
  ])("describes %s", (cron, label) => {
    expect(describeCronExactly(cron)).toBe(label);
  });

  it.each(["* 9 * * 1-5", "0 9-17 * * *", "15 9 */2 * *", "not-a-cron", ""])(
    "has no description for %j",
    (cron) => {
      expect(describeCronExactly(cron)).toBeUndefined();
    },
  );
});

describe("weekdays in week order", () => {
  it.each([
    ["5,1", [1, 5]],
    ["fri,mon", [1, 5]],
    ["5-1", [0, 1, 5, 6]],
    ["7,1", [0, 1]],
    ["1,0", [0, 1]],
  ])("expands %s in week order", (dayOfWeek, days) => {
    expect(expandWeekDays(dayOfWeek)).toEqual(days);
  });

  it.each([
    ["0 9 * * 5,1", "0 9 * * 1,5"],
    ["0 9 * * 5-1", "0 9 * * 0,1,5,6"],
    ["0 9 * * 7,1", "0 9 * * 0,1"],
  ])("reads %s the same as %s", (listed, sorted) => {
    expect(humanizeCronExpression(listed)).toBe(humanizeCronExpression(sorted));
  });

  it("names days in week order", () => {
    expect(humanizeCronExpression("0 9 * * 5,1")).toBe(
      "Every Monday, Friday at 09:00",
    );
  });

  it("reads minutes and hours in order whatever order they are listed in", () => {
    expect(humanizeCronExpression("30,0 17,8 * * *")).toBe(
      humanizeCronExpression("0,30 8,17 * * *"),
    );
  });
});

describe("safeHumanizeCronExpression", () => {
  it("uses a generic label for malformed cron expressions", () => {
    expect(safeHumanizeCronExpression("not-a-cron")).toBe("Scheduled");
  });
});

describe("makeCronExpression custom interval (#15275)", () => {
  function custom(unit: CustomIntervalUnit, value: number) {
    return makeCronExpression({
      frequency: "custom",
      customInterval: { unit, value },
      minute: 15,
      hour: 9,
    });
  }

  it.each([
    ["minutes", 1, "*/1 * * * *"],
    ["minutes", 30, "*/30 * * * *"],
    ["minutes", 60, "0 * * * *"],
    ["hours", 23, "0 */23 * * *"],
    ["hours", 24, "0 0 * * *"],
    ["days", 2, "15 9 */2 * *"],
    ["days", 30, "15 9 */30 * *"],
  ] as const)("%s every %s → %s", (unit, value, expected) => {
    expect(custom(unit, value)).toBe(expected);
  });

  it.each([
    ["minutes", 61],
    ["hours", 25],
    ["days", 31],
    ["minutes", 0],
    ["hours", -3],
    ["days", 1.5],
    ["minutes", Number.NaN],
  ] as const)("%s every %s has no cron", (unit, value) => {
    expect(custom(unit, value)).toBe("");
  });

  it("only offers minute intervals that stay even across the hour (#17731)", () => {
    const valid = [1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30, 60];
    for (let value = 1; value <= 60; value++) {
      if (valid.includes(value)) {
        expect(custom("minutes", value)).toBe(
          value === 60 ? "0 * * * *" : `*/${value} * * * *`,
        );
      } else {
        expect(custom("minutes", value)).toBe("");
      }
    }
  });

  it("never emits a step at or above the field range", () => {
    const limits = { minutes: 60, hours: 24, days: 31 } as const;
    for (const unit of ["minutes", "hours", "days"] as const) {
      for (let value = -1; value <= 100; value++) {
        const step = /\*\/(\d+)/.exec(custom(unit, value))?.[1];
        if (step === undefined) continue;
        expect(Number(step)).toBeGreaterThanOrEqual(1);
        expect(Number(step)).toBeLessThan(limits[unit]);
      }
    }
  });
});

describe("custom interval field", () => {
  it.each([
    ["", Number.NaN],
    ["  ", Number.NaN],
    ["45", 45],
    ["007", 7],
    ["1.5", Number.NaN],
    ["1e1", Number.NaN],
    ["-3", Number.NaN],
  ])("parses %j as %s", (text, value) => {
    expect(parseCustomInterval(text)).toBe(value);
  });

  it("names the range of the unit when the value is outside it", () => {
    expect(getCustomIntervalError("minutes", 60)).toBeUndefined();
    expect(getCustomIntervalError("minutes", 61)).toBe("Enter 1 to 60 minutes");
    expect(getCustomIntervalError("hours", Number.NaN)).toBe(
      "Enter 1 to 24 hours",
    );
    expect(getCustomIntervalError("days", 31)).toBe("Enter 1 to 30 days");
  });

  it("states the rule for an uneven minute interval", () => {
    expect(getCustomIntervalError("minutes", 45)).toBe(
      "Use a number that divides 60, such as 10, 15, 20 or 30",
    );
  });
});
