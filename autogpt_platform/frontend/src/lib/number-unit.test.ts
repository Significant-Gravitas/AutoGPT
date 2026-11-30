import { expect, test } from "vitest";
import { withUnit } from "./number-unit";

test.each([
  ["$", "1,200", "$1,200"],
  ["€", "3.5", "€3.5"],
  ["%", "40", "40%"],
  ["°", "21", "21°"],
  ["kg", "12", "12 kg"],
  ["h", "3", "3 h"],
  [null, "7", "7"],
])("%s with %s reads %s", (unit, text, shown) => {
  expect(withUnit(text, unit)).toBe(shown);
});
