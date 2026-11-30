import { expect, test } from "vitest";
import { axisText } from "../helpers";

test.each([
  [10000, "$", "$10K"],
  [7500, "$", "$7.5K"],
  [0, "$", "$0"],
  [2500, null, "2.5K"],
  [40, "%", "40%"],
  [12.5, "h", "12.5 h"],
  [1500000, "kg", "1.5M kg"],
])("%s with %s reads %s", (value, unit, shown) => {
  expect(axisText(value, unit)).toBe(shown);
});
