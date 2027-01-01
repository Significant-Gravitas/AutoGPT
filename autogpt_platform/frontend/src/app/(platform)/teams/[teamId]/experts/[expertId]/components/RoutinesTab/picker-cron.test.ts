import { expect, it } from "vitest";
import { toPickerCron } from "./picker-cron";

it.each([
  ["0 9 * * *", "0 9 * * *"],
  ["30 0 * * *", "30 0 * * *"],
  ["00 09 * * 1-5", "0 9 * * 1,2,3,4,5"],
  ["0 16 * * 5", "0 16 * * 5"],
  ["0 9 * * 7,6", "0 9 * * 0,6"],
  ["0 9 * * 0-6", "0 9 * * *"],
  ["0 9 1 * *", "0 9 1 * *"],
  // What it can't show.
  ["7 9 * * *", null],
  ["H 9 * * 1", null],
  ["0 9-17 * * *", null],
  ["0 */2 * * *", null],
  ["0 9 1 1 *", null],
  ["0 9 1 * 1", null],
])("%s is %s in the picker", (cron, picker) => {
  const routine = { crons: [cron], timezone: "Europe/London" };
  expect(toPickerCron(routine, "Europe/London")).toBe(picker);
});

it("shows neither several times nor those of another time zone", () => {
  const nine = "0 9 * * *";
  expect(
    toPickerCron({ crons: [nine, "0 17 * * *"], timezone: "UTC" }, "UTC"),
  ).toBeNull();
  expect(
    toPickerCron({ crons: [nine], timezone: "Europe/Berlin" }, "UTC"),
  ).toBeNull();
});
