import { creditsToUsdLabel } from "@/lib/credits";
import { afterEach, expect, it, vi } from "vitest";

afterEach(() => void vi.restoreAllMocks());

it.each([
  [0, "$0"],
  [640, "$6.40"],
  [2_000, "$20"],
  [100_000, "$1,000"],
  [100_050, "$1,000.50"],
])("writes %i credits the same way in a German browser", (credits, label) => {
  vi.spyOn(Number.prototype, "toLocaleString").mockImplementation(function (
    this: number,
    locale = "de-DE",
    options,
  ) {
    return new Intl.NumberFormat(locale, options).format(this);
  });
  expect(creditsToUsdLabel(credits)).toBe(label);
});
