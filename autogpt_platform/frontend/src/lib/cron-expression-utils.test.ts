import { describe, expect, it } from "vitest";

import {
  type CustomIntervalUnit,
  getCustomIntervalError,
  humanizeCronExpression,
  makeCronExpression,
  parseCustomInterval,
  safeHumanizeCronExpression,
} from "./cron-expression-utils";

describe("humanizeCronExpression", () => {
  it("distinguishes elapsed minutes from a cron step within each hour", () => {
    expect(humanizeCronExpression("@every 45m")).toBe("Every 45 minutes");
    expect(humanizeCronExpression("*/45 * * * *")).toBe(
      "At minutes 00, 45 of every hour",
    );
  });

  it.each(["0-59/45 * * * *", "*/45,0 * * * *", "10-40/15 * * * *"])(
    "shows the original calendar rule for a compound minute field: %s",
    (expression) => {
      expect(humanizeCronExpression(expression)).toBe(
        `Cron Expression: ${expression}`,
      );
    },
  );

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
    ["fri-mon", "Friday, Saturday, Sunday, Monday"],
    ["sun,7", "Sunday"],
  ])("renders weekdays from %s", (field, days) => {
    expect(humanizeCronExpression(`0 9 * * ${field}`)).toBe(
      `Every ${days} at 09:00`,
    );
  });

  it("keeps a readable expression when a weekday step cannot be summarized", () => {
    expect(humanizeCronExpression("0 9 * * mon-fri/2")).toBe(
      "Cron Expression: 0 9 * * mon-fri/2",
    );
  });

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
    ["minutes", 15, "*/15 * * * *"],
    ["minutes", 45, "@every 45m"],
    ["minutes", 59, "@every 59m"],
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
});
