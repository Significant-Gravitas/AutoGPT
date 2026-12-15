import {
  chartTicks,
  chartUnit,
  formatTick,
  getNumericColumns,
  parseUIBlocks,
  visibleLabelIndexes,
} from "../helpers";

describe("parseUIBlocks", () => {
  it("reads the blocks from a stored result's JSON", () => {
    const output = JSON.stringify({
      type: "ui_blocks",
      blocks: [{ type: "stats", items: [{ label: "Runs", value: "12" }] }],
    });
    expect(parseUIBlocks(output)).toEqual([
      { type: "stats", items: [{ label: "Runs", value: "12" }] },
    ]);
  });

  it("skips blocks it can't draw and keeps the rest", () => {
    const blocks = parseUIBlocks({
      type: "ui_blocks",
      blocks: [
        { type: "newer_block", items: [] },
        { type: "chart", kind: "line", x_labels: ["a", "b"], series: [{ name: "x", values: [1] }] },
        { type: "chart", kind: "bar", x_labels: ["a"], series: [{ name: "x", values: ["1"] }] },
        { type: "options", items: [{ title: "Yes" }, { title: "No" }] },
      ],
    });
    expect(blocks?.map((block) => block.type)).toEqual(["options"]);
  });

  it.each([
    [{ type: "error", message: "Invalid blocks." }],
    [{ type: "ui_blocks", blocks: [] }],
    ["not json"],
    [null],
  ])("finds no cards in %p", (output) => {
    expect(parseUIBlocks(output)).toBeNull();
  });
});

describe("chartTicks", () => {
  it("starts at zero and rounds the top up", () => {
    expect(chartTicks([12, 37, 21])).toEqual([0, 10, 20, 30, 40]);
  });

  it("reaches below zero for a negative value", () => {
    expect(chartTicks([-5, 15])).toEqual([-5, 0, 5, 10, 15]);
  });

  it("still has an axis when every value is zero", () => {
    expect(chartTicks([0, 0])).toEqual([0, 1]);
  });

  it("ends for values too large to round", () => {
    expect(chartTicks([1.7e308])).toEqual([0, 1.7e308]);
    expect(chartTicks([-1.7e308])).toEqual([-1.7e308, 0]);
  });
});

it("keeps small ticks apart", () => {
  const ticks = chartTicks([0.001, 0.002]);
  const labels = ticks.map((tick) => formatTick(tick, ticks[1] - ticks[0]));
  expect(new Set(labels).size).toBe(ticks.length);
  expect(labels).toEqual(["0", "0.0005", "0.001", "0.0015", "0.002"]);
});

it.each([
  ["%", { tickSuffix: "%", caption: null }],
  ["USD/month", { tickSuffix: "", caption: "USD/month" }],
  [null, { tickSuffix: "", caption: null }],
])("chartUnit(%p) places the unit", (unit, placed) => {
  expect(chartUnit(unit)).toEqual(placed);
});

it.each([
  [0, "0"],
  [950, "950"],
  [1200, "1.2k"],
  [3_000_000, "3M"],
  [-2500, "-2.5k"],
  [0.25, "0.25"],
])("formatTick(%p) is %p", (value, label) => {
  expect(formatTick(value)).toBe(label);
});

it("spreads x labels so they don't overlap", () => {
  expect(visibleLabelIndexes(12, 280)).toEqual([0, 3, 6, 9]);
  expect(visibleLabelIndexes(3, 280)).toEqual([0, 1, 2]);
});

it("lines up columns of numbers on the right", () => {
  expect(
    getNumericColumns({
      type: "table",
      columns: ["Plan", "Seats", "Cost"],
      rows: [
        ["Pro", "12", "$1,200"],
        ["Team", "4", "-12%"],
      ],
    }),
  ).toEqual([false, true, true]);
});
