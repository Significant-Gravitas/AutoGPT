import { describe, expect, it } from "vitest";
import { pickTier } from "../src/tier";
import { TIER_ROWS } from "./helpers";

describe("pickTier", () => {
  it.each([
    [0, 0, null],
    [1, 0, "PR Opened"],
    [1, 1, "PR Merged"],
    [4, 4, "PR Merged"],
    [5, 5, "5 Merged PRs"],
    [9, 9, "5 Merged PRs"],
    [10, 10, "10 Merged PRs"],
    [24, 24, "10 Merged PRs"],
    [25, 25, "25+ Merged PRs"],
    [400, 300, "25+ Merged PRs"],
  ])("opened %i and merged %i is %s", (opened, merged, expected) => {
    expect(pickTier(TIER_ROWS, opened, merged)?.name ?? null).toBe(expected);
  });

  it("breaks a tie on merged by the higher opened threshold", () => {
    const tiers = [
      { role_id: "a", name: "Merged one", min_opened: 1, min_merged: 1 },
      { role_id: "b", name: "Merged one, opened ten", min_opened: 10, min_merged: 1 },
    ];
    expect(pickTier(tiers, 12, 1)?.name).toBe("Merged one, opened ten");
    expect(pickTier(tiers, 9, 1)?.name).toBe("Merged one");
  });

  it("picks nothing from an empty table", () => {
    expect(pickTier([], 50, 50)).toBeNull();
  });
});
