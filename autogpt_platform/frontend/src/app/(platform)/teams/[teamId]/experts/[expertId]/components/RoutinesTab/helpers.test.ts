import { expect, it } from "vitest";
import { describeRoutineTile } from "./helpers";

const ON = { enabled: true, stopped_by: null, ran_at: null };
const OFF = { ...ON, enabled: false };
const STOPPED = { ...ON, stopped_by: "nobody_responsible" as const };
const DONE = { ...OFF, ran_at: new Date("2026-12-28T09:00:00Z") };

it.each([
  [[], "0 on", "None yet"],
  [[ON, ON], "2 on", "All are on"],
  [[ON, OFF], "1 on", "1 is switched off"],
  [[ON, OFF, OFF], "1 on", "2 are switched off"],
  [[OFF, OFF], "None on", "2 are switched off"],
  [[STOPPED], "None on", "1 isn't running"],
  [[ON, STOPPED, STOPPED, OFF, DONE], "1 on", "2 aren't running"],
  [[ON, OFF, DONE], "1 on", "1 is switched off"],
  [[DONE], "None on", "1 is done"],
  [[ON, ON, ON, DONE], "3 on", "1 is done"],
  [[DONE, DONE], "None on", "2 are done"],
])("%#", (routines, value, detail) => {
  const tile = { routines, expertName: "Maria" };
  expect(describeRoutineTile({ ...tile, isPaused: false })).toEqual({
    value,
    detail,
    isWarning: routines.includes(STOPPED),
  });
  // A pause comes before anything else.
  expect(describeRoutineTile({ ...tile, isPaused: true })).toEqual({
    value,
    detail: "Nothing runs while Maria is paused",
    isWarning: false,
  });
});
