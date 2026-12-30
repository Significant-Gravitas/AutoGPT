import type { OrgSpend } from "@/app/api/__generated__/models/orgSpend";
import { server } from "@/mocks/mock-server";
import { render, screen, within } from "@/tests/integrations/test-utils";
import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";
import { TeamSpendSection } from "./TeamSpendSection";

const SPEND_URL = "http://localhost:3000/api/proxy/api/orgs/org-1/spend";

const ALPHA = {
  team_id: "team-a",
  team_name: "Alpha",
  team_is_private: false,
  includes_everyone: true,
  total_spent: 5000,
  transaction_count: 5,
  people: [
    {
      user_id: "casey",
      name: "Casey",
      is_you: false,
      total_spent: 3000,
      transaction_count: 3,
    },
    {
      user_id: "me",
      name: "Me Myself",
      is_you: true,
      total_spent: 2000,
      transaction_count: 2,
    },
  ],
};

const BETA = {
  team_id: "team-b",
  team_name: "Beta",
  team_is_private: false,
  includes_everyone: true,
  total_spent: 4000,
  transaction_count: 4,
  people: [
    {
      user_id: "bo",
      name: "Bo",
      is_you: false,
      total_spent: 4000,
      transaction_count: 4,
    },
  ],
};

const HOME = {
  team_id: null,
  team_name: null,
  team_is_private: false,
  includes_everyone: true,
  total_spent: 1000,
  transaction_count: 1,
  people: [
    {
      user_id: "ada",
      name: "Ada",
      is_you: false,
      total_spent: 1000,
      transaction_count: 1,
    },
  ],
};

function answer(spend: OrgSpend) {
  server.use(http.get(SPEND_URL, () => HttpResponse.json(spend)));
}

function rowTexts(testID: string) {
  return screen.getAllByTestId(testID).map((row) =>
    within(row)
      .getAllByRole("cell")
      .map((cell) => cell.textContent)
      .join(" | "),
  );
}

describe("TeamSpendSection", () => {
  it("shows a member their own spend, by team", async () => {
    answer({
      view: "own",
      total_spent: 2500,
      transaction_count: 3,
      teams: [
        {
          ...ALPHA,
          includes_everyone: false,
          total_spent: 2000,
          transaction_count: 2,
          people: [ALPHA.people[1]],
        },
        {
          ...HOME,
          includes_everyone: false,
          total_spent: 500,
          transaction_count: 1,
          people: [{ ...HOME.people[0], user_id: "me", is_you: true }],
        },
      ],
    });
    render(<TeamSpendSection orgId="org-1" />);

    expect(
      await screen.findByText(
        "Credits your work in this organization has used, by team.",
      ),
    ).toBeDefined();
    expect(
      screen.getByRole("columnheader", { name: "Your spend" }),
    ).toBeDefined();
    expect(rowTexts("team-spend-row")).toEqual([
      "Alpha | $20.00 | 2",
      "Organization | $5.00 | 1",
    ]);
    // Every line is theirs, so there are no people to list.
    expect(screen.queryAllByTestId("person-spend-row")).toHaveLength(0);
    expect(screen.getByTestId("org-spend-total").textContent).toBe(
      "$25.00 across 3 charges",
    );
  });

  it("shows a team admin their team by person, and only their own spend elsewhere", async () => {
    answer({
      view: "teams",
      total_spent: 5500,
      transaction_count: 6,
      teams: [
        ALPHA,
        {
          ...BETA,
          includes_everyone: false,
          total_spent: 500,
          transaction_count: 1,
          people: [
            { ...ALPHA.people[1], total_spent: 500, transaction_count: 1 },
          ],
        },
      ],
    });
    render(<TeamSpendSection orgId="org-1" />);

    expect(
      await screen.findByText(
        "Credits used in the teams you manage, by person, and your own use elsewhere in this organization.",
      ),
    ).toBeDefined();
    expect(rowTexts("team-spend-row")).toEqual([
      "Alpha | $50.00 | 5",
      "BetaYour charges only | $5.00 | 1",
    ]);
    expect(rowTexts("person-spend-row")).toEqual([
      "Casey | $30.00 | 3",
      "You | $20.00 | 2",
      "You | $5.00 | 1",
    ]);
  });

  it.each(["org", "billing"] as const)(
    "shows the %s view every team and person with totals",
    async (view) => {
      answer({
        view,
        total_spent: 10000,
        transaction_count: 10,
        teams: [ALPHA, BETA, HOME],
      });
      render(<TeamSpendSection orgId="org-1" />);

      expect(
        await screen.findByText(
          "Credits used across this organization, by team and by the person whose work it was.",
        ),
      ).toBeDefined();
      expect(
        screen.getByRole("columnheader", { name: "Team and person" }),
      ).toBeDefined();
      expect(rowTexts("team-spend-row")).toEqual([
        "Alpha | $50.00 | 5",
        "Beta | $40.00 | 4",
        "Organization | $10.00 | 1",
      ]);
      expect(rowTexts("person-spend-row")).toEqual([
        "Casey | $30.00 | 3",
        "You | $20.00 | 2",
        "Bo | $40.00 | 4",
        "Ada | $10.00 | 1",
      ]);
      expect(screen.getByTestId("org-spend-total").textContent).toBe(
        "$100.00 across 10 charges",
      );
    },
  );

  it("names a former member, who left no name, without naming who they were", async () => {
    answer({
      view: "org",
      total_spent: 4000,
      transaction_count: 4,
      teams: [
        {
          ...BETA,
          people: [{ ...BETA.people[0], name: null }],
        },
        {
          ...HOME,
          people: [{ ...HOME.people[0], user_id: null, name: null }],
        },
      ],
    });
    render(<TeamSpendSection orgId="org-1" />);

    await screen.findByTestId("org-spend-total");
    expect(rowTexts("person-spend-row")).toEqual([
      "Former member | $40.00 | 4",
      "No one recorded | $10.00 | 1",
    ]);
  });

  it.each([
    ["own", "Your work in this organization hasn't used any credits yet."],
    ["teams", "Nothing in your teams has used credits yet."],
    ["org", "No spend recorded yet."],
    ["billing", "No spend recorded yet."],
  ] as const)(
    "says when the %s view has no spend yet",
    async (view, message) => {
      answer({ view, total_spent: 0, transaction_count: 0, teams: [] });
      render(<TeamSpendSection orgId="org-1" />);

      expect((await screen.findByTestId("org-spend-empty")).textContent).toBe(
        message,
      );
      expect(screen.queryByRole("table")).toBeNull();
    },
  );

  it("offers a retry when the spend can't be loaded", async () => {
    server.use(
      http.get(SPEND_URL, () =>
        HttpResponse.json({ detail: "Failed" }, { status: 500 }),
      ),
    );
    render(<TeamSpendSection orgId="org-1" />);

    expect(
      await screen.findByRole("button", { name: "Try Again" }),
    ).toBeDefined();
  });
});
