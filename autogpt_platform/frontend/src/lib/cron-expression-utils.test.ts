import { describe, expect, it } from "vitest";

import {
  type CustomIntervalUnit,
  describeCronExactly,
  expandWeekDays,
  getCustomIntervalError,
  humanizeCronExpression,
  isCronFrequency,
  isEveryWeekDay,
  isSupportedCronExpression,
  makeCronExpression,
  parseCustomInterval,
  safeHumanizeCronExpression,
} from "./cron-expression-utils";
import { getKeptScheduleNote } from "./hooks/useSavedCron";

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
    ["45-50/5", "At minutes 45 and 50 of every hour"],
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

  it.each([
    ["0 */5 * * *", "Every 5 hours, restarting at 00:00 each day"],
    ["0 0-23/5 * * *", "Every 5 hours, restarting at 00:00 each day"],
    ["0 0/5 * * *", "Every 5 hours, restarting at 00:00 each day"],
    ["0 */7 * * *", "Every 7 hours, restarting at 00:00 each day"],
    ["0 */23 * * *", "Every 23 hours, restarting at 00:00 each day"],
    ["0 0/6 * * *", "Every 6 hours"],
    ["0 0-23/6 * * *", "Every 6 hours"],
    ["0 */6 * * 0-6", "Every 6 hours"],
  ])(
    "says an hour step with a short gap at midnight restarts each day: %s",
    (cron, label) => {
      expect(humanizeCronExpression(cron)).toBe(label);
    },
  );

  it.each([
    // Not starting from midnight, so the times are listed.
    ["0 3/6 * * *", "Every day at 03:00, 09:00, 15:00, 21:00"],
    // Stops before the end of the day.
    ["0 0-12/6 * * *", "Every day at 00:00, 06:00, 12:00"],
  ])(
    "lists the hours of %s that are not a step from midnight",
    (cron, label) => {
      expect(humanizeCronExpression(cron)).toBe(label);
    },
  );

  it.each([
    [
      "0 9 */5 * *",
      "Every 5 days at 09:00, restarting on the 1st of each month",
    ],
    [
      "15 9 */2 * *",
      "Every 2 days at 09:15, restarting on the 1st of each month",
    ],
    [
      "0 8 */30 * *",
      "Every 30 days at 08:00, restarting on the 1st of each month",
    ],
  ])("says a day step restarts each month: %s", (cron, label) => {
    expect(humanizeCronExpression(cron)).toBe(label);
  });

  it("reads a one-day step as every day", () => {
    expect(humanizeCronExpression("0 9 */1 * *")).toBe("Every day at 09:00");
  });

  it.each([
    [
      "0 9 */30,*/1 * *",
      `On day ${Array.from({ length: 31 }, (_, i) => i + 1).join(", ")} of every month at 09:00`,
    ],
    [
      "0 9 */2,15 * *",
      "On day 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31 of every month at 09:00",
    ],
    ["0 9 */10,5 * *", "On day 1, 5, 11, 21, 31 of every month at 09:00"],
    ["0 9 */10,*/15 * *", "On day 1, 11, 16, 21, 31 of every month at 09:00"],
  ])(
    "reads a list that starts with a day step as the days it runs on: %s",
    (cron, label) => {
      expect(humanizeCronExpression(cron)).toBe(label);
      expect(describeCronExactly(cron)).toBe(label);
      expect(label).not.toMatch(/NaN|days at/);
    },
  );

  it("still names the days of a list whose day step comes later", () => {
    expect(humanizeCronExpression("0 9 1,*/10 * *")).toBe(
      "On day 1, 11, 21, 31 of every month at 09:00",
    );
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
    // `?` in a list is every day, so the list is daily.
    ["1,?", "day"],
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

  it.each([
    "* 9 * * 1-5",
    "0 9-17 * * *",
    "30 */5 * * *",
    // A month restriction outside the 1st of the month.
    "0 8 * 1 *",
    "0 8 * 1-12 *",
    // The day of month and the day of week together.
    "0 8 1 * 1",
    "0 8 1 * 0-6",
    "0 8 1-31 * 1",
    "not-a-cron",
    "",
  ])("has no description for %j", (cron) => {
    expect(describeCronExactly(cron)).toBeUndefined();
  });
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

describe("every spelling of the same days reads the same", () => {
  const spellings = [
    ["1,5", "5,1", "MON,FRI", "mon,fri", "fri,mon", "1,1,5", "5,1,5", "Mon,5"],
    ["1-5", "MON-FRI", "mon-fri", "1,2,3,4,5", "1-3,4-5", "5,4,3,2,1"],
    ["0", "7", "SUN", "sun", "0,7", "7-7"],
    ["5-1", "5,6,0,1", "FRI-MON", "5-7,1", "fri-mon"],
    ["*/2", "0-6/2", "0,2,4,6", "SUN-SAT/2"],
    ["1-7/2", "0,1,3,5", "1/2,7"],
  ];

  it.each(spellings)(
    "%s and its other spellings share one label",
    (...fields) => {
      const labels = fields.map((field) =>
        humanizeCronExpression(`0 9 * * ${field}`),
      );
      expect(new Set(labels).size).toBe(1);
      expect(labels[0]).toMatch(/^Every [A-Z][a-z]+day/);
    },
  );

  it.each(spellings)(
    "%s keeps no note against its other spellings",
    (...fields) => {
      for (const field of fields) {
        expect(
          getKeptScheduleNote(`0 9 * * ${field}`, `0 9 * * ${fields[0]}`),
        ).toBe(undefined);
      }
    },
  );

  it("reads 1-5 as the five weekdays and 1-7/2 with Sunday first", () => {
    expect(humanizeCronExpression("0 9 * * MON-FRI")).toBe(
      "Every Monday, Tuesday, Wednesday, Thursday, Friday at 09:00",
    );
    expect(humanizeCronExpression("0 9 * * 1-7/2")).toBe(
      "Every Sunday, Monday, Wednesday, Friday at 09:00",
    );
  });
});

describe("a day-of-week field covering all seven days is every day", () => {
  const sevenDays = [
    "*",
    "0-6",
    "1-7",
    "0-7",
    "0,1,2,3,4,5,6",
    "SUN-SAT",
    "sun-sat",
    "MON-SUN",
    "*/1",
    "?/1",
    "1-5,6-7",
    "4-3",
  ];

  it.each(sevenDays)("%s reads as daily", (field) => {
    expect(isEveryWeekDay(field)).toBe(true);
    expect(humanizeCronExpression(`0 9 * * ${field}`)).toBe(
      "Every day at 09:00",
    );
    expect(humanizeCronExpression(`*/15 * * * ${field}`)).toBe(
      "Every 15 minutes",
    );
    expect(humanizeCronExpression(`* * * * ${field}`)).toBe("Every minute");
    expect(humanizeCronExpression(`0 */4 * * ${field}`)).toBe("Every 4 hours");
    expect(getKeptScheduleNote(`0 9 * * ${field}`, "0 9 * * *")).toBe(
      undefined,
    );
  });

  it.each(["1-5", "0-5", "1-6", "*/2", "?"])("%s is not every day", (field) => {
    expect(isEveryWeekDay(field)).toBe(false);
  });

  it("still lists a partial week", () => {
    expect(humanizeCronExpression("0 9 * * 1-5")).toMatch(/^Every Monday/);
  });
});

describe("minute steps read as the minutes they run", () => {
  it.each([
    ["*/15", "Every 15 minutes"],
    ["0/15", "Every 15 minutes"],
    ["0-59/15", "Every 15 minutes"],
    ["5/15", "At minutes 05, 20, 35, and 50 of every hour"],
    ["*/45", "At minutes 00 and 45 of every hour"],
    ["*/7", "At minutes 00, 07, 14, 21, 28, 35, 42, 49, and 56 of every hour"],
    ["*/59", "At minutes 00 and 59 of every hour"],
    ["*/1", "Every minute"],
  ])("%s → %s", (minute, label) => {
    expect(humanizeCronExpression(`${minute} * * * *`)).toBe(label);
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

  it.each([
    [1, undefined],
    [2, undefined],
    [30, undefined],
    [59, "Use a number that divides 60, such as 10, 15, 20 or 30"],
    [60, undefined],
    [61, "Enter 1 to 60 minutes"],
    [0, "Enter 1 to 60 minutes"],
    [-15, "Enter 1 to 60 minutes"],
    [7.5, "Enter 1 to 60 minutes"],
    [45, "Use a number that divides 60, such as 10, 15, 20 or 30"],
    [7, "Use a number that divides 60, such as 10, 15, 20 or 30"],
    [Number.NaN, "Enter 1 to 60 minutes"],
  ])("a custom interval of %s minutes → %j", (value, error) => {
    expect(getCustomIntervalError("minutes", value)).toBe(error);
  });

  it("states the rule for an uneven minute interval", () => {
    expect(getCustomIntervalError("minutes", 45)).toBe(
      "Use a number that divides 60, such as 10, 15, 20 or 30",
    );
  });
});

describe("a step larger than the span it steps through", () => {
  // APScheduler refuses these ("the step value is higher than the total
  // range"), so they fall back to the fields instead of failing on save.
  it.each([
    "30/45 * * * *",
    "30/30 * * * *",
    "1-1/1 * * * *",
    "45-45/1 * * * *",
    "5-10/6 * * * *",
    "0 1-1/1 * * *",
    "0 9 1-10/10 * *",
    "0 9 20/15 * *",
    "0 9 * 12/1 *",
    "0 9 * 12/2 *",
  ])("is not supported: %s", (cron) => {
    expect(isSupportedCronExpression(cron)).toBe(false);
    expect(describeCronExactly(cron)).toBeUndefined();
  });

  it.each([
    ["5/15 * * * *", "At minutes 05, 20, 35, and 50 of every hour"],
    ["5-10/5 * * * *", "At minutes 05 and 10 of every hour"],
    ["0 0-23/5 * * *", "Every 5 hours, restarting at 00:00 each day"],
    ["0 9 1-31/15 * *", "On day 1, 16, 31 of every month at 09:00"],
    ["0 9 1 1/11 *", "Every year on the 1st day of January, December at 09:00"],
  ])("still reads a step within its span: %s", (cron, label) => {
    expect(isSupportedCronExpression(cron)).toBe(true);
    expect(describeCronExactly(cron)).toBe(label);
  });
});
