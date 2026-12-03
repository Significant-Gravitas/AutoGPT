import { expect, test } from "vitest";
import { parseCronSchedule } from "./parse-cron-schedule";

test("distinguishes elapsed minutes from minute steps on the clock", () => {
  expect(parseCronSchedule("@every 45m")).toMatchObject({
    frequency: "custom",
    customInterval: { unit: "minutes", value: "45", fixedMinutes: true },
  });
  expect(parseCronSchedule("*/45 * * * *")).toMatchObject({
    frequency: "saved",
    savedExpression: "*/45 * * * *",
    savedLabel: "At minutes 00, 45 of every hour",
  });
});

test.each(["*/45,0 * * * *", "0-59/45 * * * *", "0 9 1 * 1"])(
  "keeps the entire rule when the form cannot represent %s",
  (expression) => {
    expect(parseCronSchedule(expression)).toMatchObject({
      frequency: "saved",
      savedExpression: expression,
      savedLabel: expression,
    });
  },
);
