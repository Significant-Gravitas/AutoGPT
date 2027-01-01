import { expect, it } from "vitest";
import type { StoppedPlan } from "@/services/org-team/plan-status";

import { describeRoutineTile, sayNothingRuns } from "./helpers";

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
  expect(describeRoutineTile({ routines, nothingRuns: null })).toEqual({
    value,
    detail,
    isWarning: routines.includes(STOPPED),
  });
  // That comes before anything else.
  const nothingRuns = "Nothing runs while Maria is paused";
  expect(describeRoutineTile({ routines, nothingRuns })).toEqual({
    value,
    detail: nothingRuns,
    isWarning: false,
  });
});

const PAUSED_AT = new Date("2026-12-28T09:00:00Z");

it.each([
  [null, null, null],
  [null, PAUSED_AT, "Nothing runs while Maria is paused"],
  ["ended", null, "Nothing runs until the plan is renewed"],
  ["canceled", null, "Nothing runs until Acme has a plan"],
  ["none", null, "Nothing runs until Acme has a plan"],
  // Resuming wouldn't help.
  ["ended", PAUSED_AT, "Nothing runs until the plan is renewed"],
] as const)("with the plan %s, paused %s: %s", (state, paused_at, said) => {
  const plan = state && { org_id: "acme", state, can_renew: false };
  expect(
    sayNothingRuns({ name: "Maria", paused_at }, plan as StoppedPlan, "Acme"),
  ).toBe(said);
});
