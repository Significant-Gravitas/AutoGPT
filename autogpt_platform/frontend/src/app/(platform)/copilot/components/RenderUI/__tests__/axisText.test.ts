import { expect, test } from "vitest";
import { axisText, valueText } from "../helpers";

test.each([
  [10000, "$", "$10K"],
  [7500, "$", "$7.5K"],
  [0, "$", "$0"],
  [2500, null, "2.5K"],
  [40, "%", "40%"],
  [12.5, "h", "12.5 h"],
  [1500000, "kg", "1.5M kg"],
  [0.004, null, "0.004"],
])("%s with %s reads %s", (value, unit, shown) => {
  expect(axisText(value, unit)).toBe(shown);
});

test.each([
  [10000, "$", "$10,000"],
  [1234.567, null, "1,234.57"],
  [40, "%", "40%"],
  [12.5, "h", "12.5 h"],
  [0.001, null, "0.001"],
  [0.0125, "%", "0.0125%"],
])("a tooltip shows %s with %s as %s", (value, unit, shown) => {
  expect(valueText(value, unit)).toBe(shown);
});
