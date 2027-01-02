import { describe, expect, it } from "vitest";

import { askToApprove } from "./approve-more";

const NOW = new Date(2026, 11, 22, 15);
const at = new Date(2026, 11, 22, 18);
const spent = (weekly: number | null, daily: number | null, endOfDay = at) => ({
  weekly: { used: weekly, from_zero_at: at },
  daily: { used: daily, from_zero_at: endOfDay },
  five_hour: { used: 0, from_zero_at: at },
});
const BUDGETS = {
  weekly: 2000,
  daily: null,
  five_hour: null,
  approval_threshold: 1000,
  approval_window: "week" as const,
};

describe("what approving more means", () => {
  it("names every limit that still holds", () => {
    expect(
      askToApprove({
        name: "Maria",
        teamName: "Design",
        budgets: { ...BUDGETS, daily: 500, five_hour: 200 },
        used: spent(1250, 300),
        now: NOW,
      }),
    ).toBe(
      "Maria has used $12.50 this week. Approving lets Maria go past $10.00 for everyone in Design until the week ends. The limits still hold: $20.00 a week, $5.00 a day, $2.00 in 5 hours.",
    );
  });

  it("speaks of no limit where there is none, nor of what it can't know", () => {
    expect(
      askToApprove({
        name: "Maria",
        teamName: null,
        budgets: { ...BUDGETS, weekly: null },
        used: spent(null, 0),
        now: NOW,
      }),
    ).toBe(
      "Approving lets Maria go past $10.00 for everyone in the team until the week ends.",
    );
  });

  it.each([
    ["today", at, "6:00 PM"],
    ["tomorrow", new Date(2026, 11, 23, 1), "tomorrow at 1:00 AM"],
    ["already over", new Date(2026, 11, 22, 14), "midnight UTC"],
  ])(
    "says until when on the reader's clock, where the server counts by the day: %s",
    (_when, endOfDay, until) => {
      expect(
        askToApprove({
          name: "Maria",
          teamName: "Customer Success and Onboarding",
          budgets: { ...BUDGETS, approval_window: "day" },
          used: spent(1250, 1100, endOfDay),
          now: NOW,
        }),
      ).toBe(
        `Maria has used $11.00 today. Approving lets Maria go past $10.00 for everyone in the team until ${until}. The limits still hold: $20.00 a week.`,
      );
    },
  );

  it("says the server's own midnight where it sends no time", () => {
    expect(
      askToApprove({
        name: "Maria",
        teamName: "Design",
        budgets: { ...BUDGETS, approval_window: "day" },
        used: null,
        now: NOW,
      }),
    ).toBe(
      "Approving lets Maria go past $10.00 for everyone in Design until midnight UTC. The limits still hold: $20.00 a week.",
    );
  });
});
