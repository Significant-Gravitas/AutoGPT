import {
  cellKey,
  fitColumns,
  MIN_COLUMN_WIDTH,
  naturalColumnWidths,
  sheetColumns,
  totalWidth,
} from "../helpers";

describe("naturalColumnWidths", () => {
  it("takes each column's widest cell", () => {
    const cells = {
      [cellKey(0, 0)]: 40,
      [cellKey(0, 1)]: 90,
      [cellKey(1, 0)]: 120,
      [cellKey(1, 1)]: 60,
    };
    expect(naturalColumnWidths(cells, 2, 2)).toEqual([120, 90]);
  });

  it("gives a column with no measured cell the minimum", () => {
    expect(naturalColumnWidths({ [cellKey(0, 0)]: 40 }, 2, 1)).toEqual([40, MIN_COLUMN_WIDTH]);
  });
});

describe("fitColumns", () => {
  it("spreads a table that fits across the width", () => {
    expect(fitColumns([100, 60], 300)).toEqual([170, 130]);
  });

  it("wraps the wide columns so a slightly wide table fits", () => {
    // The macros table: label, whole bar, per 100 g.
    const widths = fitColumns([120, 150, 90], 328);
    expect(widths[2]).toBe(90);
    expect(totalWidth(widths)).toBeLessThanOrEqual(328);
  });

  it("keeps squeezed columns at the minimum and lets the table scroll", () => {
    const widths = fitColumns([300, 300, 300, 300, 300], 328);
    expect(widths).toEqual(Array(5).fill(MIN_COLUMN_WIDTH));
    expect(totalWidth(widths)).toBeGreaterThan(328);
  });

  it("never widens a narrow column to the minimum", () => {
    const widths = fitColumns([30, 400, 400], 328);
    expect(widths[0]).toBe(30);
  });
});

describe("sheetColumns", () => {
  it("leaves a wide table unsqueezed", () => {
    expect(sheetColumns([300, 300], 360)).toEqual([300, 300]);
  });

  it("spreads one that fits", () => {
    expect(sheetColumns([100, 100], 300)).toEqual([150, 150]);
  });
});
