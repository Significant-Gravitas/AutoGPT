import { describe, expect, it } from "vitest";

import { csvCell, neutralizeCsvFormula } from "./csv";

describe("neutralizeCsvFormula", () => {
  it.each([
    "=1+1",
    "+1+1",
    "-1+1",
    "@SUM(A1)",
    "\t1",
    "\r1",
    "  =1+1",
    "\u0000=1+1",
    "\u007f@x",
    " =1",
  ])("puts an apostrophe before %j", (text) => {
    expect(neutralizeCsvFormula(text)).toBe(`'${text}`);
  });

  it.each(["hello", "", "  hi", "a=1", "2026-01-15T10:00:00Z", "-5.00", "12"])(
    "leaves %j as it is",
    (text) => {
      expect(neutralizeCsvFormula(text)).toBe(text);
    },
  );
});

describe("csvCell", () => {
  it("quotes the cell and doubles quotes after neutralizing it", () => {
    expect(csvCell('=HYPERLINK("x")')).toBe('"\'=HYPERLINK(""x"")"');
  });

  it("writes nullish values as an empty cell", () => {
    expect(csvCell(null)).toBe('""');
    expect(csvCell(undefined)).toBe('""');
  });

  it("keeps numbers, negative ones too", () => {
    expect(csvCell(-12.5)).toBe('"-12.5"');
  });
});
