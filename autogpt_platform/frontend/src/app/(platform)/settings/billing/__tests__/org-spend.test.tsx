import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgSpend } from "@/app/api/__generated__/models/orgSpend";
import type { PersonSpend } from "@/app/api/__generated__/models/personSpend";
import type { TeamSpend } from "@/app/api/__generated__/models/teamSpend";
import {
  act,
  fireEvent,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { planOf } from "@/tests/integrations/org-plan";

import { showCard, SPEND_CARD_ID } from "../components/OrgBilling/helpers";
import {
  closeOrgBilling,
  findCharges,
  NADIA,
  NICHOLAS,
  openOrgBilling,
  planForMember,
  PRIYA,
  SAM,
  teamOf,
  TODAY,
} from "./org-billing-fixtures";

vi.mock("@/hooks/useIsBillingEnabled", () => ({
  useIsBillingEnabled: () => true,
  useBillingStatus: () => ({ isBillingEnabled: true, isResolved: true }),
}));

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(TODAY);
});

afterEach(closeOrgBilling);

const LEFT = { ...SAM, user_id: "user-left", name: null };

function used(
  person: OrgMemberResponse | null,
  cents: number,
  isYou = false,
): PersonSpend {
  return {
    user_id: person?.user_id ?? null,
    name: person?.name ?? null,
    is_you: isYou,
    total_spent: cents,
    transaction_count: 1,
  };
}

function spentIn(
  id: string | null,
  name: string | null,
  people: PersonSpend[],
  isWhole = true,
): TeamSpend {
  return {
    team_id: id,
    team_name: name,
    includes_everyone: isWhole,
    total_spent: people.reduce((sum, one) => sum + one.total_spent, 0),
    transaction_count: people.length,
    people,
  };
}

function spendOf(view: OrgSpend["view"], teams: TeamSpend[]): OrgSpend {
  return {
    view,
    total_spent: teams.reduce((sum, team) => sum + team.total_spent, 0),
    transaction_count: teams.length,
    teams,
  };
}

const DECEMBER = spendOf("org", [
  spentIn("team-sales", "Sales", [used(SAM, 30_000), used(NADIA, 10_000)]),
  spentIn("team-finance", "Finance", [used(PRIYA, 8_000), used(SAM, 2_000)]),
  spentIn(null, null, [used(NICHOLAS, 6_000, true)]),
  spentIn("team-general", "General", [used(null, 3_000), used(LEFT, 1_000)]),
  spentIn("team-gone", null, [used(SAM, 500)]),
]);
const NOVEMBER = spendOf("org", [
  spentIn("team-sales", "Sales", [used(SAM, 50_500)]),
]);
const NOTHING = spendOf("org", []);

const TEAMS = [
  teamOf("team-general", "General", { is_default: true }),
  teamOf("team-sales", "Sales"),
  teamOf("team-finance", "Finance", { join_policy: "PRIVATE" }),
];

// The spend of the days asked for, as the server narrows it, and the days it
// was asked for.
function spendByDays(answers: {
  month: OrgSpend;
  before?: OrgSpend;
  ever?: OrgSpend;
}) {
  const asked: { from: string | null; to: string | null }[] = [];
  const handler = http.get("*/api/orgs/:orgId/spend", ({ request }) => {
    const query = new URL(request.url).searchParams;
    const from = query.get("from");
    asked.push({ from, to: query.get("to") });
    if (!from) return HttpResponse.json(answers.ever ?? answers.month);
    if (from.startsWith("2026-11-01"))
      return HttpResponse.json(answers.before ?? NOTHING);
    return HttpResponse.json(answers.month);
  });
  return { asked, handler };
}

async function card(title = "Where the credits went") {
  const region = within(await screen.findByRole("region", { name: title }));
  await region.findAllByText(/\$/);
  return region;
}

function rowsOf(region: Awaited<ReturnType<typeof card>>) {
  return region.getAllByTestId("spend-row").map((row) => row.textContent);
}

async function openAsOwner(
  answers: Parameters<typeof spendByDays>[0] = {
    month: DECEMBER,
    before: NOVEMBER,
  },
) {
  const { asked, handler } = spendByDays(answers);
  openOrgBilling({
    viewer: NICHOLAS,
    plan: planOf(),
    teams: TEAMS,
    handlers: [handler],
  });
  return { asked, user: userEvent.setup() };
}

describe("Where an organization's credits went", () => {
  it("lists every team, the largest first, against the same days last month", async () => {
    const { asked } = await openAsOwner();

    const region = await card();
    await waitFor(() =>
      expect(rowsOf(region)).toEqual([
        "SSales2 people used credits$400.00",
        "FFinancePrivate2 people used credits$100.00",
        "AAcmeCompany-wide1 person used credits$60.00",
        "GGeneralEveryone1 person used credits$40.00",
        "A deleted team1 person used credits$5.00",
      ]),
    );
    expect(region.getByText("Total").parentElement?.textContent).toBe(
      "Total$605.00",
    );
    expect(
      await region.findByText(
        "$605.00 this month · $100.00 more than Nov 1 to 23",
      ),
    ).toBeDefined();
    expect(asked).toContainEqual({
      from: "2026-12-01T00:00:00.000Z",
      to: null,
    });
    expect(asked).toContainEqual({
      from: "2026-11-01T00:00:00.000Z",
      to: "2026-11-23T23:59:59.999Z",
    });
  });

  it.each([
    [NOTHING, "$605.00 this month · $605.00 more than Nov 1 to 23"],
    [DECEMBER, "$605.00 this month · The same as Nov 1 to 23"],
    [
      spendOf("org", [spentIn("team-sales", "Sales", [used(SAM, 70_500)])]),
      "$605.00 this month · $100.00 less than Nov 1 to 23",
    ],
  ])("says how the month compares", async (before, line) => {
    await openAsOwner({ month: DECEMBER, before });
    expect(await (await card()).findByText(line)).toBeDefined();
  });

  it("holds an organization's first month against nothing", async () => {
    const { handler } = spendByDays({ month: DECEMBER });
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(),
      madeAt: new Date("2026-12-03T00:00:00Z"),
      handlers: [handler],
    });
    expect(
      await (
        await card()
      ).findByText("$605.00 this month · Acme's first month"),
    ).toBeDefined();
  });

  it.each([
    [
      "Last month",
      "Nov 1 to 30",
      "$505.00 in November",
      { from: "2026-11-01T00:00:00.000Z", to: "2026-11-30T23:59:59.999Z" },
    ],
    [
      "Last 30 days",
      "Nov 24 to Dec 23",
      "$605.00 in the last 30 days",
      { from: "2026-11-24T00:00:00.000Z", to: null },
    ],
    [
      "Since Acme started",
      "Mar 3 to Dec 23",
      "$605.00 since Mar 3",
      { from: null, to: null },
    ],
  ])("shows %s", async (choice, label, line, days) => {
    const { asked, user } = await openAsOwner();
    const region = await card();

    await user.click(region.getByRole("button", { name: "Dec 1 to 23" }));
    await user.click(
      await screen.findByRole("menuitemradio", { name: choice }),
    );

    expect(await region.findByText(line)).toBeDefined();
    expect(region.getByRole("button", { name: label })).toBeDefined();
    expect(asked).toContainEqual(days);
    // The plan's own fact keeps meaning this month.
    expect(
      screen
        .getByRole("button", { name: "$605.00, see where it went" })
        .closest("div")?.textContent,
    ).toContain("Used this month");
  });

  it("shows the days chosen, once they are the right way round", async () => {
    const { asked, user } = await openAsOwner();
    const region = await card();
    await user.click(region.getByRole("button", { name: "Dec 1 to 23" }));
    await user.click(
      await screen.findByRole("menuitem", { name: "Choose dates" }),
    );
    const dialog = within(
      await screen.findByRole("dialog", { name: "Choose dates" }),
    );

    fireEvent.change(dialog.getByLabelText("From"), {
      target: { value: "2026-12-14" },
    });
    fireEvent.change(dialog.getByLabelText("To"), {
      target: { value: "2026-12-07" },
    });
    expect(
      dialog.getByText("Pick a day on or after the first one."),
    ).toBeDefined();
    await user.click(dialog.getByRole("button", { name: "Show these days" }));
    expect(screen.getByRole("dialog", { name: "Choose dates" })).toBeDefined();

    fireEvent.change(dialog.getByLabelText("From"), {
      target: { value: "2026-12-02" },
    });
    await user.click(dialog.getByRole("button", { name: "Show these days" }));

    expect(await region.findByText("$605.00 from Dec 2 to 7")).toBeDefined();
    expect(asked).toContainEqual({
      from: "2026-12-02T00:00:00.000Z",
      to: "2026-12-07T23:59:59.999Z",
    });
  });

  it("opens the dates on the organization's first day when all of them are shown", async () => {
    const { user } = await openAsOwner();
    const region = await card();
    await user.click(region.getByRole("button", { name: "Dec 1 to 23" }));
    await user.click(
      await screen.findByRole("menuitemradio", { name: "Since Acme started" }),
    );
    await user.click(
      await region.findByRole("button", { name: "Mar 3 to Dec 23" }),
    );
    await user.click(
      await screen.findByRole("menuitem", { name: "Choose dates" }),
    );

    const dialog = within(
      await screen.findByRole("dialog", { name: "Choose dates" }),
    );
    expect(dialog.getByLabelText<HTMLInputElement>("From").value).toBe(
      "2026-03-03",
    );
    expect(dialog.getByLabelText<HTMLInputElement>("To").value).toBe(
      "2026-12-23",
    );
  });

  it("opens a team to its people, a person to their teams, and goes back", async () => {
    const { user } = await openAsOwner();
    await user.click((await card()).getByRole("button", { name: /^S?Sales/ }));

    const team = within(await screen.findByRole("dialog", { name: "Sales" }));
    expect(
      team.getByText("$400.00 this month · 66% of Acme's total"),
    ).toBeDefined();
    expect(team.getAllByRole("listitem").map((row) => row.textContent)).toEqual(
      ["Sam Okafor$300.00", "Nadia Rahman$100.00"],
    );

    await user.click(team.getByRole("button", { name: /^Sam Okafor/ }));
    const person = within(
      await screen.findByRole("dialog", { name: "Sam Okafor" }),
    );
    expect(person.getByText("$325.00 this month, in 3 teams")).toBeDefined();
    expect(
      person.getAllByRole("listitem").map((row) => row.textContent),
    ).toEqual([
      "SSales$300.00",
      "FFinancePrivate$20.00",
      "A deleted team$5.00",
    ]);

    await user.click(person.getByRole("button", { name: "Back to Sales" }));
    expect(await screen.findByRole("dialog", { name: "Sales" })).toBeDefined();
  });

  it("gives the focus back to the row that opened the panel", async () => {
    const { user } = await openAsOwner();
    const region = await card();
    const sales = region.getByRole("button", { name: /^S?Sales/ });
    await user.click(sales);
    await user.click(
      within(await screen.findByRole("dialog")).getByRole("button", {
        name: /^Sam Okafor/,
      }),
    );

    await user.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    await waitFor(() => expect(document.activeElement).toBe(sales));
  });

  it.each([
    [
      "a team",
      /^S?Sales/,
      null,
      "Every charge in Sales",
      "Sales's charges",
      { team_id: "team-sales" },
    ],
    [
      "the organization's own work",
      /^A?Acme ?Company-wide/,
      null,
      "Every company-wide charge",
      "Company-wide charges",
      { in_no_team: "true" },
    ],
    [
      "a person",
      /^S?Sales/,
      /^Sam Okafor/,
      "Every charge by Sam",
      "Sam's charges",
      { initiated_by_user_id: SAM.user_id },
    ],
  ])(
    "goes from %s to every charge of theirs, and back",
    async (_, row, person, label, heading, part) => {
      const asked: URLSearchParams[] = [];
      const { handler } = spendByDays({ month: DECEMBER, before: NOVEMBER });
      openOrgBilling({
        viewer: NICHOLAS,
        plan: planOf(),
        teams: TEAMS,
        handlers: [
          handler,
          http.get("*/api/credits/transactions", ({ request }) => {
            asked.push(new URL(request.url).searchParams);
            return HttpResponse.json({
              view: "org",
              transactions: [],
              next_cursor: null,
            });
          }),
        ],
      });
      const user = userEvent.setup();
      await user.click((await card()).getByRole("button", { name: row }));
      const panel = within(await screen.findByRole("dialog"));
      if (person)
        await user.click(await panel.findByRole("button", { name: person }));
      await user.click(await panel.findByRole("button", { name: label }));

      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
      await waitFor(() =>
        expect(document.activeElement?.getAttribute("aria-label")).toBe(
          heading,
        ),
      );
      const theirs = await findCharges(heading);
      expect(Object.fromEntries(asked.at(-1) ?? [])).toEqual({
        transaction_count_limit: "25",
        from: "2026-12-01T00:00:00.000Z",
        ...part,
      });

      await user.click(theirs.getByRole("button", { name: "Show earlier" }));
      const earlier = await findCharges(heading);
      expect(earlier.getByText("Mar 3 to Dec 23 · Newest first")).toBeDefined();
      expect(Object.fromEntries(asked.at(-1) ?? [])).toEqual({
        transaction_count_limit: "25",
        ...part,
      });

      await user.click(
        earlier.getByRole("button", { name: "Show all charges" }),
      );
      const all = await findCharges("Latest charges");
      expect(
        all.queryByRole("button", { name: "Show all charges" }),
      ).toBeNull();
      expect(Object.fromEntries(asked.at(-1) ?? [])).toEqual({
        transaction_count_limit: "25",
      });
      expect(document.activeElement).toBe(
        screen.getByRole("region", { name: "Latest charges" }),
      );
    },
  );

  function chargesBy(person: OrgMemberResponse, count: number) {
    return Array.from({ length: count }, (_, index) => ({
      id: `${person.user_id}-${index}`,
      transaction_key: `${person.user_id}-${index}`,
      transaction_time: "2026-12-22T15:05:00Z",
      transaction_type: "USAGE",
      activity_type: "agent_run",
      amount: -100,
      agent_name: `Run ${index}`,
      team_id: "team-sales",
      team_name: "Sales",
      initiated_by_user_id: person.user_id,
      initiated_by_name: person.name,
      initiated_by_you: false,
      charges: [],
    }));
  }

  it("starts the list afresh for another person of the same name", async () => {
    const other = { ...SAM, user_id: "user-sam-too" };
    const { handler } = spendByDays({
      month: spendOf("org", [
        spentIn("team-sales", "Sales", [used(SAM, 700)]),
        spentIn("team-finance", "Finance", [used(other, 600)]),
      ]),
    });
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(),
      teams: TEAMS,
      handlers: [
        handler,
        http.get("*/api/credits/transactions", ({ request }) => {
          const id = new URL(request.url).searchParams.get(
            "initiated_by_user_id",
          );
          return HttpResponse.json({
            view: "org",
            transactions: chargesBy(id === other.user_id ? other : SAM, 7),
            next_cursor: null,
          });
        }),
      ],
    });
    const user = userEvent.setup();
    async function showChargesOf(team: RegExp) {
      await user.click((await card()).getByRole("button", { name: team }));
      const panel = within(await screen.findByRole("dialog"));
      await user.click(await panel.findByRole("button", { name: /^Sam/ }));
      await user.click(
        await panel.findByRole("button", { name: "Every charge by Sam" }),
      );
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
      return findCharges("Sam's charges");
    }

    const first = await showChargesOf(/^S?Sales/);
    expect(first.getAllByTestId("charged-to")).toHaveLength(5);
    await user.click(first.getByRole("button", { name: "Show more" }));
    expect(first.getAllByTestId("charged-to")).toHaveLength(7);

    const second = await showChargesOf(/^F?Finance/);
    expect(second.getAllByTestId("charged-to")).toHaveLength(5);
  });

  it("shows nobody else's charges for a person whose account is gone", async () => {
    const { handler } = spendByDays({
      month: spendOf("org", [
        spentIn("team-sales", "Sales", [
          used(SAM, 700),
          { ...used(null, 300), name: "Ada Brook" },
        ]),
      ]),
    });
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(),
      teams: TEAMS,
      handlers: [
        handler,
        http.get("*/api/credits/transactions", () =>
          HttpResponse.json({
            view: "org",
            transactions: chargesBy(SAM, 2),
            next_cursor: null,
          }),
        ),
      ],
    });
    const user = userEvent.setup();
    await user.click((await card()).getByRole("button", { name: /^S?Sales/ }));
    const panel = within(await screen.findByRole("dialog"));
    expect(
      await panel.findByRole("region", { name: "Latest charges" }),
    ).toBeDefined();

    await user.click(panel.getByRole("button", { name: /^Not started/ }));
    expect(
      await screen.findByRole("dialog", { name: "Not started by a person" }),
    ).toBeDefined();
    expect(panel.queryByRole("region", { name: "Latest charges" })).toBeNull();
    expect(panel.queryByRole("button", { name: /^Every charge/ })).toBeNull();
  });

  it("asks for a panel's charges again when they can't be read", async () => {
    let isDown = true;
    const { handler } = spendByDays({ month: DECEMBER });
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(),
      teams: TEAMS,
      handlers: [
        handler,
        http.get("*/api/credits/transactions", () =>
          isDown
            ? HttpResponse.json({ detail: "down" }, { status: 503 })
            : HttpResponse.json({
                view: "org",
                transactions: chargesBy(SAM, 1),
                next_cursor: null,
              }),
        ),
      ],
    });
    const user = userEvent.setup();
    await user.click((await card()).getByRole("button", { name: /^S?Sales/ }));
    const panel = within(await screen.findByRole("dialog"));
    const charges = within(
      await panel.findByRole("region", { name: "Latest charges" }),
    );
    expect(await charges.findByText("Couldn't load")).toBeDefined();

    isDown = false;
    await user.click(charges.getByRole("button", { name: "Try again" }));
    expect(await charges.findByText("Run 0")).toBeDefined();
    expect(charges.queryByText("Couldn't load")).toBeNull();
  });

  it("leaves the way back to all charges when a team's can't be read", async () => {
    const { handler } = spendByDays({ month: DECEMBER });
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(),
      teams: TEAMS,
      handlers: [
        handler,
        http.get("*/api/credits/transactions", ({ request }) =>
          new URL(request.url).searchParams.has("team_id")
            ? HttpResponse.json({ detail: "down" }, { status: 503 })
            : HttpResponse.json({
                view: "org",
                transactions: chargesBy(SAM, 1),
                next_cursor: null,
              }),
        ),
      ],
    });
    const user = userEvent.setup();
    await user.click((await card()).getByRole("button", { name: /^S?Sales/ }));
    const panel = within(await screen.findByRole("dialog"));
    await user.click(
      await panel.findByRole("button", { name: "Every charge in Sales" }),
    );

    const failed = await findCharges("Sales's charges");
    await failed.findByRole("button", { name: "Try Again" });
    expect(
      failed.getByRole("heading", { name: "Sales's charges" }),
    ).toBeDefined();
    await user.click(failed.getByRole("button", { name: "Show all charges" }));

    const all = await findCharges("Latest charges");
    expect(await all.findByText("Run 0")).toBeDefined();
    expect(document.activeElement).toBe(
      screen.getByRole("region", { name: "Latest charges" }),
    );
  });

  it("tells a billing manager in the panel who sees what a charge was for", async () => {
    const { handler } = spendByDays({
      month: spendOf("billing", [
        spentIn("team-sales", "Sales", [used(SAM, 700)]),
      ]),
    });
    openOrgBilling({
      viewer: PRIYA,
      plan: planOf(),
      teams: TEAMS,
      handlers: [
        handler,
        http.get("*/api/credits/transactions", () =>
          HttpResponse.json({
            view: "billing",
            transactions: chargesBy(SAM, 1).map((charge) => ({
              ...charge,
              agent_name: null,
              details_hidden: true,
            })),
            next_cursor: null,
          }),
        ),
      ],
    });
    const user = userEvent.setup();
    await user.click((await card()).getByRole("button", { name: /^S?Sales/ }));
    const panel = within(await screen.findByRole("dialog"));
    expect(
      await panel.findByText(
        "Which workflow it was is shown to the person who ran it, Sales's team admins, and the owner and admins.",
      ),
    ).toBeDefined();

    await user.click(panel.getByRole("button", { name: /^Sam Okafor/ }));
    expect(
      await panel.findByText(
        "Which workflow it was is shown to the person who ran it, their team's admins, and the owner and admins.",
      ),
    ).toBeDefined();
  });

  it("marks a private team the reader isn't told of, once the row says so", async () => {
    const legal = { ...spentIn("team-legal", "Legal", [used(SAM, 900)]) };
    const { handler } = spendByDays({
      month: spendOf("billing", [
        Object.assign(legal, { team_is_private: true }),
      ]),
    });
    openOrgBilling({
      viewer: PRIYA,
      plan: planOf(),
      teams: TEAMS,
      handlers: [handler],
    });
    expect(rowsOf(await card())).toEqual([
      "LLegalPrivate1 person used credits$9.00",
    ]);
  });

  it("says what the company-wide row holds", async () => {
    const { user } = await openAsOwner();
    await user.click(
      (await card()).getByRole("button", { name: /^A?Acme ?Company-wide/ }),
    );

    const panel = within(await screen.findByRole("dialog"));
    expect(
      panel.getByText("Work that belongs to all of Acme, not to one team."),
    ).toBeDefined();
    await user.click(
      panel.getByRole("button", { name: /^Nicholas Reed \(you\)/ }),
    );
    expect(await screen.findByText("$60.00 this month")).toBeDefined();
  });

  it("opens no deleted team, nobody who left and nothing no person started", async () => {
    const { user } = await openAsOwner();
    const region = await card();
    expect(region.getByText("A deleted team").closest("button")).toBeNull();

    await user.click(region.getByRole("button", { name: /^G?General/ }));
    const panel = within(await screen.findByRole("dialog"));
    expect(
      panel.getAllByRole("listitem").map((row) => row.textContent),
    ).toEqual(["Not started by a person$30.00", "Former member$10.00"]);
    expect(
      panel.queryByRole("button", { name: /^(Former member|Not started)/ }),
    ).toBeNull();
  });

  it("shows eight people of a large team, then all", async () => {
    const many = Array.from({ length: 20 }, (_, index) =>
      used({ ...SAM, user_id: `u-${index}`, name: `Person ${index}` }, 100),
    );
    const { user } = await openAsOwner({
      month: spendOf("org", [spentIn("team-general", "General", many)]),
    });
    await user.click(
      (await card()).getByRole("button", { name: /^G?General/ }),
    );

    const panel = within(await screen.findByRole("dialog"));
    expect(panel.getAllByRole("listitem")).toHaveLength(8);
    await user.click(panel.getByRole("button", { name: "Show all 20" }));
    expect(panel.getAllByRole("listitem")).toHaveLength(20);
  });

  it("keeps the days when nothing was used in them", async () => {
    await openAsOwner({ month: NOTHING, before: NOVEMBER, ever: NOVEMBER });

    const region = await card();
    expect(
      region.getByText("No workflow runs or paid tools from Dec 1 to 23."),
    ).toBeDefined();
    expect(region.getByRole("button", { name: "Dec 1 to 23" })).toBeDefined();
    expect(region.queryByText("Total")).toBeNull();
  });

  it("says what will show when nothing was ever used", async () => {
    await openAsOwner({ month: NOTHING });

    expect(
      await screen.findByText(
        "When a workflow runs in Acme, what it used shows here, by team and person.",
      ),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Dec 1 to 23" })).toBeNull();
  });

  it("still lets you pick days when refunds took back all that was used", async () => {
    const { user } = await openAsOwner({
      month: NOTHING,
      before: NOVEMBER,
      ever: spendOf("org", [spentIn("team-sales", "Sales", [used(SAM, 0)])]),
    });

    const region = await card();
    expect(
      region.getByText("No workflow runs or paid tools from Dec 1 to 23."),
    ).toBeDefined();
    await user.click(region.getByRole("button", { name: "Dec 1 to 23" }));
    await user.click(
      await screen.findByRole("menuitemradio", { name: "Last month" }),
    );
    expect(
      await (await card()).findByText("$505.00 in November"),
    ).toBeDefined();
  });

  it("lists a team whose use was taken back, and doesn't call it no use", async () => {
    await openAsOwner({
      month: spendOf("org", [spentIn("team-sales", "Sales", [used(SAM, 0)])]),
    });

    const region = await card();
    expect(rowsOf(region)).toEqual(["SSales1 person used credits$0.00"]);
    expect(region.queryByText(/^No workflow runs/)).toBeNull();
    expect(screen.queryByText("Nothing yet")).toBeNull();
  });

  it("can be asked for again when it can't be read", async () => {
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(),
      handlers: [
        http.get("*/api/orgs/:orgId/spend", () =>
          HttpResponse.json({ detail: "down" }, { status: 503 }),
        ),
      ],
    });
    expect(
      await screen.findByRole("button", { name: "Try Again" }),
    ).toBeDefined();
    expect(screen.getByRole("heading", { name: "Team plan" })).toBeDefined();
  });

  it.each([
    [
      "nothing was ever used",
      () => HttpResponse.json(NOTHING),
      /^When a workflow runs in Acme/,
    ],
    [
      "it can't be read",
      () => HttpResponse.json({ detail: "down" }, { status: 503 }),
      "Try Again",
    ],
  ])("can be gone to when %s", async (_when, answer, shows) => {
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(),
      handlers: [http.get("*/api/orgs/:orgId/spend", answer)],
    });
    await screen.findByText(shows);

    act(() => showCard(SPEND_CARD_ID));
    expect(document.activeElement).toBe(
      screen.getByRole("region", { name: "Where the credits went" }),
    );
  });

  it("marks a private team by the row's own word when the teams can't be read", async () => {
    const { handler } = spendByDays({
      month: spendOf("org", [
        Object.assign(
          spentIn("team-finance", "Finance", [used(PRIYA, 8_000)]),
          {
            team_is_private: true,
          },
        ),
      ]),
    });
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(),
      handlers: [
        handler,
        http.get("*/api/orgs/:orgId/workspaces", () =>
          HttpResponse.json({ detail: "down" }, { status: 503 }),
        ),
      ],
    });
    expect(rowsOf(await card())).toEqual([
      "FFinancePrivate1 person used credits$80.00",
    ]);
  });

  it("is where Used this month leads", async () => {
    const { user } = await openAsOwner();
    await card();
    await user.click(
      await screen.findByRole("button", { name: "$605.00, see where it went" }),
    );
    expect(document.activeElement?.getAttribute("aria-label")).toBe(
      "Where the credits went",
    );
  });
});

describe("The spend of someone who doesn't look after the plan", () => {
  const PLATFORM_AND_ELSEWHERE = spendOf("teams", [
    spentIn("team-platform", "Platform", [
      used(SAM, 16_000, true),
      used(NADIA, 4_000),
    ]),
    spentIn("team-growth", "Growth", [used(SAM, 5_000, true)], false),
  ]);

  it("shows a member what their own work used, by team", async () => {
    const { handler } = spendByDays({
      month: spendOf("own", [
        spentIn("team-sales", "Sales", [used(SAM, 21_435, true)], false),
        spentIn(null, null, [used(SAM, 5_130, true)], false),
      ]),
    });
    openOrgBilling({
      viewer: SAM,
      plan: planForMember(),
      teams: TEAMS,
      handlers: [handler],
    });

    const region = await card("What your work used");
    expect(
      region.getByText("$265.65 this month. Acme pays, not you."),
    ).toBeDefined();
    expect(rowsOf(region)).toEqual([
      "SSales$214.35",
      "AAcmeCompany-wide$51.30",
    ]);
    expect(region.queryByRole("button", { name: /^S?Sales/ })).toBeNull();
    expect(
      screen.queryByRole("region", { name: "Where the credits went" }),
    ).toBeNull();
  });

  it("doesn't name a private team a member has left, and opens nothing", async () => {
    const unnamed = spentIn("team-legal", null, [used(SAM, 900, true)], false);
    const { handler } = spendByDays({
      month: spendOf("own", [
        Object.assign(unnamed, { team_is_private: true }),
        spentIn("team-gone", null, [used(SAM, 500, true)], false),
      ]),
    });
    openOrgBilling({
      viewer: SAM,
      plan: planForMember(),
      teams: TEAMS,
      handlers: [
        handler,
        http.get("*/api/credits/transactions", () =>
          HttpResponse.json({
            view: "own",
            transactions: [
              {
                id: "left",
                transaction_key: "left",
                transaction_time: "2026-12-22T15:05:00Z",
                transaction_type: "USAGE",
                activity_type: "agent_run",
                amount: -900,
                agent_name: "Contract check",
                team_id: "team-legal",
                team_name: null,
                team_is_private: true,
                initiated_by_user_id: SAM.user_id,
                initiated_by_name: SAM.name,
                initiated_by_you: true,
                charges: [],
              },
            ],
            next_cursor: null,
          }),
        ),
      ],
    });

    const region = await card("What your work used");
    expect(rowsOf(region)).toEqual([
      "A private teamPrivate$9.00",
      "A deleted team$5.00",
    ]);
    expect(region.queryByRole("link")).toBeNull();
    expect(
      region.queryByRole("button", { name: /^A private team/ }),
    ).toBeNull();
    const charges = await findCharges("Your charges");
    expect(charges.getByText("A private team")).toBeDefined();
  });

  it("tells a member who used nothing what will show", async () => {
    const { handler } = spendByDays({ month: spendOf("own", []) });
    openOrgBilling({
      viewer: SAM,
      plan: planForMember(),
      handlers: [handler],
    });
    expect(
      await screen.findByText(
        "When a workflow you start runs, what it used shows here, by team. Acme pays for it, not you. Chats use your allowance instead.",
      ),
    ).toBeDefined();
  });

  it("shows a team's admin its people, and their own use apart", async () => {
    const { handler } = spendByDays({ month: PLATFORM_AND_ELSEWHERE });
    openOrgBilling({
      viewer: SAM,
      plan: planForMember(),
      teams: [
        teamOf("team-platform", "Platform", { is_team_admin: true }),
        teamOf("team-growth", "Growth"),
      ],
      handlers: [handler],
    });

    const region = await card("Where Platform's credits went");
    expect(rowsOf(region)).toEqual([
      "Sam Okafor (you)$160.00",
      "Nadia Rahman$40.00",
    ]);
    expect(
      region.getByText("Platform", { selector: "span" }).parentElement
        ?.textContent,
    ).toBe("Platform$200.00");
    await userEvent
      .setup()
      .click(screen.getByRole("tab", { name: "Your use" }));
    expect(rowsOf(await card("What your work used"))).toEqual([
      "PPlatform$160.00",
      "GGrowth$50.00",
    ]);
  });

  it("keeps a team's admin their card when the teams can't be read", async () => {
    const { handler } = spendByDays({ month: PLATFORM_AND_ELSEWHERE });
    openOrgBilling({
      viewer: SAM,
      plan: planForMember(),
      handlers: [
        handler,
        http.get("*/api/orgs/:orgId/workspaces", () =>
          HttpResponse.json({ detail: "down" }, { status: 503 }),
        ),
      ],
    });

    expect(rowsOf(await card("Where Platform's credits went"))).toEqual([
      "Sam Okafor (you)$160.00",
      "Nadia Rahman$40.00",
    ]);
  });

  it("brings a team's admin their card with the retry of a month that couldn't be read", async () => {
    let isDown = true;
    openOrgBilling({
      viewer: SAM,
      plan: planForMember(),
      handlers: [
        http.get("*/api/orgs/:orgId/spend", () =>
          isDown
            ? HttpResponse.json({ detail: "down" }, { status: 503 })
            : HttpResponse.json(PLATFORM_AND_ELSEWHERE),
        ),
      ],
    });
    const failed = within(
      await screen.findByRole("region", { name: "What your work used" }),
    );
    const retry = await failed.findByRole("button", { name: "Try Again" });

    isDown = false;
    await userEvent.setup().click(retry);
    expect(await card("Where Platform's credits went")).toBeDefined();
  });

  it("names both teams of an admin of one and billing manager of another", async () => {
    const { handler } = spendByDays({
      month: spendOf("teams", [
        spentIn("team-platform", "Platform", [used(NADIA, 20_000)]),
        spentIn("team-growth", "Growth", [used(NADIA, 10_000)]),
      ]),
    });
    openOrgBilling({
      viewer: SAM,
      plan: planForMember(),
      teams: [
        teamOf("team-platform", "Platform", { is_team_admin: true }),
        teamOf("team-growth", "Growth"),
      ],
      handlers: [handler],
    });

    expect(rowsOf(await card("Where your teams' credits went"))).toEqual([
      "PPlatform1 person used credits$200.00",
      "GGrowth1 person used credits$100.00",
    ]);
  });

  it("shows a team's own billing manager the same, though no admin", async () => {
    const { handler } = spendByDays({ month: PLATFORM_AND_ELSEWHERE });
    openOrgBilling({
      viewer: SAM,
      plan: planForMember(),
      teams: [
        teamOf("team-platform", "Platform"),
        teamOf("team-growth", "Growth"),
      ],
      handlers: [handler],
    });

    expect(rowsOf(await card("Where Platform's credits went"))).toEqual([
      "Sam Okafor (you)$160.00",
      "Nadia Rahman$40.00",
    ]);
  });

  it("shows the admin of two teams both, and none they don't manage", async () => {
    const { handler } = spendByDays({
      month: spendOf("teams", [
        spentIn("team-platform", "Platform", [used(NADIA, 20_000)]),
        spentIn("team-growth", "Growth", [used(SAM, 10_000, true)]),
        spentIn("team-sales", "Sales", [used(SAM, 5_000, true)], false),
      ]),
    });
    openOrgBilling({
      viewer: SAM,
      plan: planForMember(),
      teams: [
        teamOf("team-platform", "Platform", { is_team_admin: true }),
        teamOf("team-growth", "Growth", { is_team_admin: true }),
        teamOf("team-sales", "Sales"),
      ],
      handlers: [handler],
    });

    const region = await card("Where your teams' credits went");
    expect(rowsOf(region)).toEqual([
      "PPlatform1 person used credits$200.00",
      "GGrowth1 person used credits$100.00",
    ]);
    expect(region.getByText("Your teams").parentElement?.textContent).toBe(
      "Your teams$300.00",
    );
    await userEvent
      .setup()
      .click(region.getByRole("button", { name: /^P?Platform/ }));
    const panel = within(await screen.findByRole("dialog"));
    expect(panel.getByText("$200.00 this month")).toBeDefined();
    await userEvent
      .setup()
      .click(panel.getByRole("button", { name: /^Nadia/ }));
    expect(
      await panel.findByText("$200.00 this month in your teams"),
    ).toBeDefined();
  });
});

describe("The spend of an organization without a plan", () => {
  const NO_PLAN = {
    state: "none",
    tier: null,
    ends_at: null,
    full_access_until: null,
    seats: null,
    seats_in_use: null,
  } as const;
  const EARLIER = { month: NOTHING, before: NOTHING, ever: NOVEMBER };
  const MINE = spendOf("own", [
    spentIn("team-sales", "Sales", [used(SAM, 700, true)], false),
  ]);

  it("shows who looks after the plan what was spent before, days without use included", async () => {
    const { handler } = spendByDays(EARLIER);
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(NO_PLAN),
      handlers: [handler],
    });

    const region = within(
      await screen.findByRole("region", { name: "Where the credits went" }),
    );
    expect(
      await region.findByText(
        "No workflow runs or paid tools from Dec 1 to 23.",
      ),
    ).toBeDefined();
    expect(region.getByRole("button", { name: "Dec 1 to 23" })).toBeDefined();
    expect(
      await screen.findByRole("region", { name: "Latest charges" }),
    ).toBeDefined();
    expect(screen.getByText(/^Credits pay for workflow runs/)).toBeDefined();
  });

  it("shows a member what their own work used before", async () => {
    const { handler } = spendByDays({
      month: spendOf("own", []),
      before: spendOf("own", []),
      ever: MINE,
    });
    openOrgBilling({
      viewer: SAM,
      plan: planForMember(NO_PLAN),
      handlers: [handler],
    });

    const region = within(
      await screen.findByRole("region", { name: "What your work used" }),
    );
    expect(
      await region.findByText(
        "No workflow runs or paid tools from Dec 1 to 23.",
      ),
    ).toBeDefined();
    expect(screen.queryByText("Where the credits went")).toBeNull();
  });

  it.each([
    ["the owner", NICHOLAS, planOf(NO_PLAN), "org"],
    ["a member", SAM, planForMember(NO_PLAN), "own"],
  ] as const)(
    "shows %s the plan alone when nothing was ever spent, and no card on the way",
    async (_who, viewer, plan, view) => {
      const { asked, handler } = spendByDays({ month: spendOf(view, []) });
      const arrival = Promise.withResolvers<void>();
      openOrgBilling({
        viewer,
        plan,
        handlers: [
          handler,
          http.get("*/api/orgs/:orgId/plan", async () => {
            await arrival.promise;
            return HttpResponse.json(plan);
          }),
        ],
      });
      const cards =
        /^(Where the credits went|What your work used|You haven't used)/;
      try {
        await waitFor(() => expect(asked.length).toBeGreaterThan(0));
        expect(screen.queryByRole("region", { name: cards })).toBeNull();
      } finally {
        arrival.resolve();
      }

      expect(await screen.findByText(/need a plan for Acme/)).toBeDefined();
      await waitFor(() => expect(asked.at(-1)?.from).toBeNull());
      expect(
        await screen.findByText(
          "A plan of your own lives in your personal account.",
        ),
      ).toBeDefined();
      expect(screen.queryByRole("region", { name: cards })).toBeNull();
      expect(screen.queryByRole("region", { name: /charges$/i })).toBeNull();
    },
  );

  it("says so when it can't be read whether anything was spent, and asks again", async () => {
    let isDown = true;
    const { handler } = spendByDays(EARLIER);
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(NO_PLAN),
      handlers: [
        http.get("*/api/orgs/:orgId/spend", () =>
          isDown
            ? HttpResponse.json({ detail: "down" }, { status: 503 })
            : undefined,
        ),
        handler,
      ],
    });
    const failed = within(
      await screen.findByRole("region", { name: "Where the credits went" }),
    );
    const retry = await failed.findByRole("button", { name: "Try Again" });

    isDown = false;
    await userEvent.setup().click(retry);
    expect(
      await screen.findByText(
        "No workflow runs or paid tools from Dec 1 to 23.",
      ),
    ).toBeDefined();
  });
});
