import { focusManager } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { OrgSpend } from "@/app/api/__generated__/models/orgSpend";
import { act, screen, waitFor, within } from "@/tests/integrations/test-utils";

import {
  closeOrgBilling,
  expectAddress,
  findCharges,
  LAST_DAY_DEC_20,
  LAST_DAY_DEC_31,
  NADIA,
  openOrgBilling,
  planForMember,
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

afterEach(() => {
  closeOrgBilling();
  focusManager.setFocused(undefined);
});

const PAYS =
  "Acme pays for you here, so you don't need a plan of your own. Nicholas looks after the plan.";
const JAN_7 = new Date("2027-01-08T00:00:00Z");
const ENDED = {
  state: "ended",
  ends_at: LAST_DAY_DEC_20,
  full_access_until: LAST_DAY_DEC_20,
} satisfies Partial<OrgPlanResponse>;

function used(person: OrgMemberResponse, cents: number) {
  return {
    user_id: person.user_id,
    name: person.name,
    is_you: person === SAM,
    total_spent: cents,
    transaction_count: 1,
  };
}

function inTeam(
  name: string,
  people: ReturnType<typeof used>[],
  isWhole = true,
) {
  return {
    team_id: `team-${name.toLowerCase()}`,
    team_name: name,
    includes_everyone: isWhole,
    total_spent: people.reduce((sum, one) => sum + one.total_spent, 0),
    transaction_count: people.length,
    people,
  };
}

function spendOf(...teams: ReturnType<typeof inTeam>[]): OrgSpend {
  return {
    view: "teams",
    total_spent: teams.reduce((sum, team) => sum + team.total_spent, 0),
    transaction_count: teams.length,
    teams,
  };
}

const PLATFORM = inTeam("Platform", [used(SAM, 16_000), used(NADIA, 4_000)]);
const GROWTH = inTeam("Growth", [used(SAM, 5_000)]);
const ELSEWHERE = inTeam("Growth", [used(SAM, 5_000)], false);

function administers(...names: string[]) {
  return ["Platform", "Growth"].map((name) =>
    teamOf(`team-${name.toLowerCase()}`, name, {
      is_team_admin: names.includes(name),
    }),
  );
}

function charge(name: string, team: string, by: OrgMemberResponse) {
  return {
    id: name,
    transaction_key: name,
    transaction_time: "2026-12-23T16:42:00Z",
    transaction_type: "USAGE",
    activity_type: "agent_run",
    amount: -71,
    agent_name: name,
    team_id: `team-${team.toLowerCase()}`,
    team_name: team,
    initiated_by_user_id: by.user_id,
    initiated_by_name: by.name,
    initiated_by_you: by === SAM,
    charges: [],
  };
}

// As the server answers them: narrowed to the team and the person asked for.
function chargesOf(
  transactions: ReturnType<typeof charge>[],
  older: ReturnType<typeof charge>[] = [],
) {
  return http.get("*/api/credits/transactions", ({ request }) => {
    const query = new URL(request.url).searchParams;
    const isOlder = query.has("cursor");
    const team = query.get("team_id");
    const person = query.get("initiated_by_user_id");
    return HttpResponse.json({
      view: "teams",
      transactions: (isOlder ? older : transactions).filter(
        (one) =>
          (!team || one.team_id === team) &&
          (!person || one.initiated_by_user_id === person),
      ),
      next_cursor: older.length > 0 && !isOlder ? "older" : null,
    });
  });
}

function readAgain() {
  act(() => {
    focusManager.setFocused(false);
    focusManager.setFocused(true);
  });
}

function cards() {
  return screen
    .getAllByRole("region")
    .map((region) => region.getAttribute("aria-label"))
    .filter((name) => name && !name.startsWith("Notifications"));
}

async function team(plan = planForMember(), search = "") {
  openOrgBilling({
    viewer: SAM,
    plan,
    search,
    spend: spendOf(PLATFORM, ELSEWHERE),
    teams: administers("Platform"),
    handlers: [
      chargesOf([
        charge("Nightly check", "Platform", NADIA),
        charge("Lead list", "Growth", SAM),
        charge("Release notes", "Platform", SAM),
      ]),
    ],
  });
  await screen.findByRole("tab", { name: "Platform" });
}

describe("A team admin's Billing", () => {
  it("has the team's side, with your own use on top, and yours", async () => {
    await team();

    expect(screen.getByText(PAYS)).toBeDefined();
    const yourUse = await screen.findByRole("button", { name: /^Your use/ });
    expect(yourUse.textContent).toMatch(/This month\$210\.00$/);
    await findCharges("Platform's charges");
    expect(cards()).toEqual([
      "Where Platform's credits went",
      "Platform's charges",
    ]);
    expect(
      screen.getByText(
        `You're a team admin of Platform, so you see everyone's work there. Your own work in other teams is on "Your use".`,
      ),
    ).toBeDefined();

    await userEvent.setup().click(yourUse);
    await expectAddress("?tab=you");
    await screen.findByText("$210.00 this month. Acme pays, not you.");
    expect(cards()).toEqual([
      "Your allowance",
      "What your work used",
      "Your charges",
    ]);
    expect(
      screen.getByText("A plan of your own lives in your personal account."),
    ).toBeDefined();
  });

  it("lists your own charges in every team, also those you don't manage", async () => {
    await team(planForMember(), "?tab=you");
    const yours = await findCharges("Your charges");

    expect(
      yours
        .getAllByTestId("charged-to")
        .map((line) => line.closest("button")?.textContent),
    ).toEqual([
      "Lead listGrowth · Today, 4:42 PMToday, 4:42 PM$0.71",
      "Release notesPlatform · Today, 4:42 PMToday, 4:42 PM$0.71",
    ]);
  });

  it("lists the team's charges by person, without your work elsewhere", async () => {
    await team();
    await findCharges("Platform's charges");

    expect(
      screen
        .getAllByTestId("charged-to")
        .map((line) => line.closest("button")?.textContent),
    ).toEqual([
      "Nightly checkNadia Rahman · Today, 4:42 PMToday, 4:42 PM$0.71",
      "Release notesSam Okafor (you) · Today, 4:42 PMToday, 4:42 PM$0.71",
    ]);
  });

  it("doesn't call it no charges when only the newest are elsewhere", async () => {
    openOrgBilling({
      viewer: SAM,
      plan: planForMember(),
      spend: spendOf(PLATFORM, GROWTH),
      teams: administers("Platform", "Growth"),
      handlers: [
        chargesOf(
          [charge("Lead list", "Sales", SAM)],
          [charge("Nightly check", "Platform", NADIA)],
        ),
      ],
    });

    const card = await findCharges("Charges in your teams");
    expect(
      card.getByText("None of the newest charges were in your teams."),
    ).toBeDefined();
    await userEvent
      .setup()
      .click(card.getByRole("button", { name: "Show more" }));
    expect(await card.findByText("Nightly check")).toBeDefined();
  });

  it("opens a person to what they did in the team, and to their charges", async () => {
    await team();
    const user = userEvent.setup();
    const spend = within(
      await screen.findByRole("region", {
        name: "Where Platform's credits went",
      }),
    );
    await user.click(await spend.findByRole("button", { name: /^Nadia/ }));

    const panel = within(await screen.findByRole("dialog"));
    expect(panel.getByText("$40.00 this month in Platform")).toBeDefined();
    const latest = within(
      await panel.findByRole("region", { name: "Latest charges" }),
    );
    expect(
      (await latest.findAllByRole("listitem")).map((row) => row.textContent),
    ).toEqual(["Nightly checkPlatform · Today, 4:42 PM$0.71"]);

    await user.click(
      panel.getByRole("button", { name: "Every charge by Nadia" }),
    );
    const theirs = await findCharges("Nadia's charges");
    expect(theirs.getByText("Nightly check")).toBeDefined();
    expect(theirs.queryByText("Release notes")).toBeNull();

    await user.click(theirs.getByRole("button", { name: "Show all charges" }));
    const all = await findCharges("Platform's charges");
    expect(all.getByText("Release notes")).toBeDefined();
  });

  it("speaks of both teams of someone who manages two", async () => {
    openOrgBilling({
      viewer: SAM,
      plan: planForMember(),
      spend: spendOf(PLATFORM, GROWTH),
      teams: administers("Platform", "Growth"),
      handlers: [chargesOf([charge("Nightly check", "Platform", NADIA)])],
    });

    expect(
      await screen.findByRole("tab", { name: "Your teams" }),
    ).toBeDefined();
    await findCharges("Charges in your teams");
    expect(screen.getByTestId("charged-to").textContent).toBe(
      "Nadia Rahman · Platform",
    );
    expect(
      screen.getByText(/^You're a team admin of Platform and Growth, so/),
    ).toBeDefined();
  });

  it("doesn't call a team's own billing manager its admin", async () => {
    openOrgBilling({
      viewer: SAM,
      plan: planForMember(),
      spend: spendOf(PLATFORM, ELSEWHERE),
      teams: administers(),
    });

    expect(await screen.findByRole("tab", { name: "Platform" })).toBeDefined();
    expect(
      await screen.findByText(/^You manage billing for Platform, so/),
    ).toBeDefined();
    expect(screen.queryByText(/team admin of/)).toBeNull();
  });

  it("keeps a team's side for its billing manager in a month it used nothing", async () => {
    openOrgBilling({
      viewer: SAM,
      plan: planForMember(),
      teams: administers(),
      handlers: [
        http.get("*/api/orgs/:orgId/spend", ({ request }) =>
          HttpResponse.json(
            new URL(request.url).searchParams.has("from")
              ? spendOf()
              : spendOf(PLATFORM),
          ),
        ),
        chargesOf([charge("Nightly check", "Platform", NADIA)]),
      ],
    });

    expect(await screen.findByRole("tab", { name: "Platform" })).toBeDefined();
    expect(
      await screen.findByText(/^You manage billing for Platform, so/),
    ).toBeDefined();
    expect(
      await screen.findByRole("region", { name: "Platform's charges" }),
    ).toBeDefined();
  });

  it("has no side where no team of theirs ever used anything", async () => {
    openOrgBilling({
      viewer: SAM,
      plan: planForMember(),
      spend: spendOf(),
      teams: administers(),
      handlers: [chargesOf([])],
    });

    expect(
      await screen.findByRole("region", { name: "Your charges" }),
    ).toBeDefined();
    expect(screen.queryByRole("tablist")).toBeNull();
  });

  it("names no team and leaves no charge out when it can't be told which they are", async () => {
    openOrgBilling({
      viewer: SAM,
      plan: planForMember(),
      teams: administers("Platform"),
      handlers: [
        http.get("*/api/orgs/:orgId/spend", ({ request }) =>
          new URL(request.url).searchParams.has("from")
            ? HttpResponse.json(spendOf(PLATFORM))
            : HttpResponse.json({ detail: "down" }, { status: 503 }),
        ),
        chargesOf([
          charge("Nightly check", "Platform", NADIA),
          charge("Lead list", "Growth", SAM),
          charge("Ad report", "Growth", NADIA),
        ]),
      ],
    });

    expect(
      await screen.findByRole("tab", { name: "Your teams" }),
    ).toBeDefined();
    const charges = await findCharges("Charges in your teams");
    expect(
      charges.getAllByTestId("charged-to").map((line) => line.textContent),
    ).toEqual([
      "Nadia Rahman · Platform",
      "Sam Okafor (you) · Growth",
      "Nadia Rahman · Growth",
    ]);
    expect(
      screen.getByText(/^You manage billing for your teams, so/),
    ).toBeDefined();
  });

  it("knows a team by its first use this month, before the spend of all days does", async () => {
    openOrgBilling({
      viewer: SAM,
      plan: planForMember(),
      teams: administers(),
      handlers: [
        http.get("*/api/orgs/:orgId/spend", ({ request }) =>
          HttpResponse.json(
            new URL(request.url).searchParams.has("from")
              ? spendOf(PLATFORM)
              : spendOf(),
          ),
        ),
      ],
    });
    expect(await screen.findByRole("tab", { name: "Platform" })).toBeDefined();
  });

  it("opens the manager of two teams to what they did there, not elsewhere", async () => {
    openOrgBilling({
      viewer: SAM,
      plan: planForMember(),
      spend: spendOf(PLATFORM, GROWTH),
      teams: administers("Platform", "Growth"),
      handlers: [
        chargesOf([
          charge("Lead list", "Sales", SAM),
          charge("Weekly post", "Growth", SAM),
          charge("Release notes", "Platform", SAM),
        ]),
      ],
    });
    const user = userEvent.setup();
    const spend = within(
      await screen.findByRole("region", {
        name: "Where your teams' credits went",
      }),
    );
    await user.click(await spend.findByRole("button", { name: /^P?Platform/ }));
    await user.click(
      within(await screen.findByRole("dialog")).getByRole("button", {
        name: /^Sam Okafor/,
      }),
    );

    const latest = within(
      within(
        await screen.findByRole("dialog", { name: /^Sam Okafor/ }),
      ).getByRole("region", { name: "Latest charges in Platform" }),
    );
    expect(await latest.findByText("Release notes")).toBeDefined();
    expect(latest.queryByText("Lead list")).toBeNull();
    expect(latest.queryByText("Weekly post")).toBeNull();
  });

  it("doesn't go back to waiting when a month that failed answers after all", async () => {
    let isDown = true;
    const arrival = Promise.withResolvers<void>();
    onTestFinished(() => arrival.resolve());
    const askedForAll = vi.fn();
    openOrgBilling({
      viewer: SAM,
      plan: planForMember(),
      teams: administers("Platform"),
      handlers: [
        http.get("*/api/orgs/:orgId/spend", async ({ request }) => {
          if (isDown)
            return HttpResponse.json({ detail: "down" }, { status: 503 });
          if (!new URL(request.url).searchParams.has("from")) {
            askedForAll();
            await arrival.promise;
          }
          return HttpResponse.json(spendOf(PLATFORM));
        }),
        // Not in yet either.
        http.get("*/api/orgs/:orgId/workspaces", async () => {
          await arrival.promise;
          return HttpResponse.json(administers("Platform"));
        }),
      ],
    });
    const failed = within(
      await screen.findByRole("region", { name: "What your work used" }),
    );
    const retry = await failed.findByRole("button", { name: "Try Again" });

    isDown = false;
    await userEvent.setup().click(retry);
    await waitFor(() => expect(askedForAll).toHaveBeenCalled());
    expect(
      await screen.findByRole("tab", { name: "Your teams" }),
    ).toBeDefined();

    arrival.resolve();
    expect(await screen.findByRole("tab", { name: "Platform" })).toBeDefined();
  });

  it("waits for the teams before it names them", async () => {
    const arrival = Promise.withResolvers<void>();
    const asked = vi.fn();
    openOrgBilling({
      viewer: SAM,
      plan: planForMember(),
      spend: spendOf(PLATFORM, ELSEWHERE),
      handlers: [
        http.get("*/api/orgs/:orgId/workspaces", async () => {
          asked();
          await arrival.promise;
          return HttpResponse.json(administers("Platform", "Growth"));
        }),
      ],
    });
    try {
      await screen.findByText(PAYS);
      await waitFor(() => expect(asked).toHaveBeenCalled());
      expect(screen.queryByRole("tab")).toBeNull();
    } finally {
      arrival.resolve();
    }
    expect(
      await screen.findByRole("tab", { name: "Your teams" }),
    ).toBeDefined();
  });

  it("keeps its tabs while the month is read again, and when that fails", async () => {
    let answer: OrgSpend | null = spendOf(PLATFORM, ELSEWHERE);
    const refused = vi.fn();
    openOrgBilling({
      viewer: SAM,
      plan: planForMember(),
      teams: administers("Platform"),
      handlers: [
        http.get("*/api/orgs/:orgId/spend", () => {
          if (answer) return HttpResponse.json(answer);
          refused();
          return HttpResponse.json({ detail: "down" }, { status: 503 });
        }),
      ],
    });
    const tab = await screen.findByRole("tab", { name: "Platform" });
    await screen.findByText(/^\$200\.00 this month/);

    answer = null;
    readAgain();
    await waitFor(() => expect(refused).toHaveBeenCalled());
    // A later amount on the page is past the refusal and the read after it. The
    // same tab, not one like it: it never left.
    answer = spendOf(
      inTeam("Platform", [used(SAM, 16_000), used(NADIA, 9_000)]),
    );
    await waitFor(() => {
      readAgain();
      expect(screen.getByText(/^\$250\.00 this month/)).toBeDefined();
    });
    expect(screen.getByRole("tab", { name: "Platform" })).toBe(tab);
  });

  it("puts a plan that has ended above both sides", async () => {
    await team(planForMember(ENDED));

    const plan = await screen.findByRole("region", {
      name: "Your organization's plan",
    });
    expect(
      plan.compareDocumentPosition(screen.getByRole("tablist")) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    const yourUse = await screen.findByRole("button", { name: /^Your use/ });
    expect(yourUse.textContent).toBe("Your useThis month$210.00");
  });

  it.each([
    ["keeps both sides", "anything was spent before", spendOf(PLATFORM)],
    ["has no sides", "nothing ever was", spendOf()],
  ])("without a plan %s when %s", async (_sides, _when, ever) => {
    const noPlan = planForMember({ state: "none", tier: null, ends_at: null });
    openOrgBilling({
      viewer: SAM,
      plan: noPlan,
      teams: administers("Platform"),
      handlers: [
        http.get("*/api/orgs/:orgId/spend", ({ request }) =>
          HttpResponse.json(
            new URL(request.url).searchParams.has("from") ? spendOf() : ever,
          ),
        ),
        chargesOf([]),
      ],
    });

    await screen.findByRole("region", { name: "Your organization's plan" });
    if (ever.teams.length > 0) {
      expect(
        await screen.findByRole("tab", { name: "Platform" }),
      ).toBeDefined();
      expect(
        await screen.findByRole("region", {
          name: "Where Platform's credits went",
        }),
      ).toBeDefined();
      return;
    }
    expect(
      await screen.findByText(
        "A plan of your own lives in your personal account.",
      ),
    ).toBeDefined();
    expect(screen.queryByRole("tablist")).toBeNull();
    expect(cards()).toEqual(["Your organization's plan"]);
  });
});

describe("The end of the plan, to those who can't renew it", () => {
  it.each([
    [
      "on its last day",
      LAST_DAY_DEC_31,
      "Acme's plan ends on Thu, Dec 31. After that it's read-only until renewed. Nothing you make will be deleted. Nicholas, its owner, looks after the plan.",
    ],
    [
      "some days after its last day",
      new Date("2027-01-04T00:00:00Z"),
      "Acme's plan ends on Thu, Dec 31. Everything works until Sun, Jan 3. After that it's read-only until renewed. Nothing you make will be deleted. Nicholas, its owner, looks after the plan.",
    ],
  ])(
    "is told two weeks ahead, when all stops %s",
    async (_, until, sentence) => {
      openOrgBilling({
        viewer: SAM,
        plan: planForMember(),
        status: {
          state: "ending",
          ends_at: LAST_DAY_DEC_31,
          full_access_until: until,
        },
      });

      expect(await screen.findByText(sentence)).toBeDefined();
      expect(screen.getByText("Ends Dec 31")).toBeDefined();
      expect(screen.queryByText(PAYS)).toBeNull();
      expect(
        await screen.findByRole("button", { name: "Ask Nicholas" }),
      ).toBeDefined();
      expect(
        await screen.findByRole("region", { name: "Your allowance" }),
      ).toBeDefined();
    },
  );

  it("speaks of an owner without a name by their role two weeks ahead", async () => {
    openOrgBilling({
      viewer: SAM,
      plan: planForMember({ owner_name: "nicholas@acme.com" }),
      status: {
        state: "ending",
        ends_at: LAST_DAY_DEC_31,
        full_access_until: LAST_DAY_DEC_31,
      },
    });

    expect(
      await screen.findByText(
        "Acme's plan ends on Thu, Dec 31. After that it's read-only until renewed. Nothing you make will be deleted. Its owner looks after the plan.",
      ),
    ).toBeDefined();
  });

  it.each([
    [
      planForMember({ owner_name: "nicholas@acme.com" }),
      "Acme pays for you here, so you don't need a plan of your own. Its owner looks after the plan.",
    ],
    [
      planForMember({ state: "none", owner_name: "nicholas@acme.com" }),
      "Its owner can ask AutoGPT for one.",
    ],
  ])(
    "speaks of an owner without a name by their role",
    async (plan, sentence) => {
      openOrgBilling({ viewer: SAM, plan });
      expect(await screen.findByText(sentence)).toBeDefined();
      expect(screen.queryByText(/nicholas@acme\.com/)).toBeNull();
    },
  );

  it("isn't mentioned when it can't be read", async () => {
    const refused = vi.fn();
    openOrgBilling({
      viewer: SAM,
      plan: planForMember(),
      handlers: [
        http.get("*/api/orgs/:orgId/plan-status", () => {
          refused();
          return HttpResponse.json({ detail: "down" }, { status: 503 });
        }),
      ],
    });
    expect(
      await screen.findByRole("region", { name: "Your charges" }),
    ).toBeDefined();
    await waitFor(() => expect(refused).toHaveBeenCalled());
    expect(screen.getByText(PAYS)).toBeDefined();
  });

  it("says until when everything works in the grace days", async () => {
    openOrgBilling({
      viewer: SAM,
      plan: planForMember({
        ...ENDED,
        state: "grace",
        full_access_until: JAN_7,
      }),
    });

    expect(
      await screen.findByText(
        "The plan ended on Dec 20. Everything works until Jan 7, 2027. After that, workflows and chats are read-only until it's renewed.",
      ),
    ).toBeDefined();
    expect(screen.getByText("Ended")).toBeDefined();
    expect(
      await screen.findByRole("button", { name: "Ask Nicholas to renew" }),
    ).toBeDefined();
    expect(
      screen.queryByRole("region", { name: "Your organization's plan" }),
    ).toBeNull();
  });

  it("says once it has ended who can renew it, what stopped and what is kept", async () => {
    openOrgBilling({ viewer: SAM, plan: planForMember(ENDED) });

    const plan = within(
      await screen.findByRole("region", { name: "Your organization's plan" }),
    );
    expect(plan.getByText("Team plan")).toBeDefined();
    expect(plan.getByText("Ended")).toBeDefined();
    expect(
      plan.getByRole("heading", { name: "Acme's plan ended on Dec 20" }),
    ).toBeDefined();
    expect(
      plan.getByText(
        "Workflows and chats are read-only until it's renewed. Nothing was deleted, and you don't need a plan of your own.",
      ),
    ).toBeDefined();
    const people = within(
      await plan.findByRole("list", { name: "Who can renew it" }),
    );
    expect(
      people
        .getAllByRole("listitem")
        .map((person) => person.lastElementChild?.textContent),
    ).toEqual([
      "Nicholas ReedOwner",
      "Priya ShahBilling manager",
      "Jonas WeberAdmin & billing",
      "Nadia RahmanAdmin",
    ]);
    expect(
      plan.getByRole("list", { name: "Stopped until it's renewed" }),
    ).toBeDefined();
    expect(plan.getByRole("list", { name: "Kept" })).toBeDefined();
    expect(screen.queryByText(PAYS)).toBeNull();
    expect(screen.getAllByRole("button", { name: /^Ask/ })).toHaveLength(1);
    expect(
      await screen.findByRole("region", { name: "Your charges" }),
    ).toBeDefined();
    expect(screen.queryByRole("region", { name: "Your allowance" })).toBeNull();

    await userEvent
      .setup()
      .click(plan.getByRole("button", { name: "Ask Nicholas to renew" }));
    expect(
      await screen.findByRole("dialog", { name: "Ask Nicholas to renew" }),
    ).toBeDefined();
  });

  it("asks for who can renew it again when they couldn't be read", async () => {
    let isDown = true;
    openOrgBilling({
      viewer: SAM,
      plan: planForMember(ENDED),
      handlers: [
        http.get("*/api/orgs/:orgId/members", () =>
          isDown
            ? HttpResponse.json({ detail: "down" }, { status: 503 })
            : undefined,
        ),
      ],
    });
    const plan = within(
      await screen.findByRole("region", { name: "Your organization's plan" }),
    );
    const again = await plan.findByRole("button", { name: "Try again" });
    isDown = false;
    await userEvent.setup().click(again);
    expect(await plan.findByText("Nicholas Reed")).toBeDefined();
  });

  it.each([
    [
      "canceled",
      { state: "canceled", ends_at: null } as const,
      "Acme's plan was canceled",
      "Running workflows and chatting on AutoGPT's models need a new one. Chats on your own AI connection don't.",
    ],
    [
      "missing",
      { state: "none", tier: null, ends_at: null } as const,
      "Acme has no plan yet",
      "Running workflows and chatting on AutoGPT's models need a plan for Acme. A plan of your own doesn't count here. Chats on your own AI connection don't.",
    ],
  ])(
    "says when it is %s, and whom to ask",
    async (_, state, headline, message) => {
      openOrgBilling({ viewer: SAM, plan: planForMember(state) });

      const plan = within(
        await screen.findByRole("region", { name: "Your organization's plan" }),
      );
      expect(plan.getByRole("heading", { name: headline })).toBeDefined();
      expect(plan.getByText(message)).toBeDefined();
      expect(
        await plan.findByRole("button", { name: "Ask Nicholas" }),
      ).toBeDefined();
      expect(plan.queryByText("Who can renew it")).toBeNull();
      expect(plan.queryByRole("list")).toBeNull();
      expect(screen.getAllByRole("button", { name: /^Ask/ })).toHaveLength(1);
    },
  );
});
