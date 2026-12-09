import { describe, expect, it } from "vitest";
import { idea, max } from "../__fixtures__/feeds";
import { toIdeaView, toStarterView } from "../rowHelpers";

const gets = [
  { label: "Who churned", detail: "accounts that cancelled, with their plan" },
  { label: "What moved", detail: "the change since last week, and why" },
];

describe("an idea's view", () => {
  it("carries what the customer will get, as stored with the idea", () => {
    const stored = { ...idea("i1", "Find 20 agencies", max), gets };

    expect(toIdeaView(stored).gets).toEqual(gets);
    expect(toStarterView(stored).gets).toEqual(gets);
  });

  it("carries none for an idea stored before", () => {
    const before = idea("i1", "Find 20 agencies", max);

    expect(toIdeaView(before).gets).toEqual([]);
    expect(toStarterView(before).gets).toEqual([]);
  });
});
