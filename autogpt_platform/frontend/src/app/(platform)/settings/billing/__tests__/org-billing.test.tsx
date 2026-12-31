import { focusManager } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { OrgSpend } from "@/app/api/__generated__/models/orgSpend";
import type { TeamSpend } from "@/app/api/__generated__/models/teamSpend";
import { server } from "@/mocks/mock-server";
import { ORG_HEADER_NAME } from "@/services/org-team/header-names";
import { useOrgTeamStore } from "@/services/org-team/store";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import { act, screen, waitFor, within } from "@/tests/integrations/test-utils";

import {
  closeOrgBilling,
  expectAddress,
  JONAS,
  LAST_DAY_DEC_20,
  LAST_DAY_DEC_31,
  NADIA,
  NICHOLAS,
  openOrgBilling,
  PEOPLE,
  planForMember,
  planOf,
  PRIYA,
  SAM,
  TODAY,
} from "./org-billing-fixtures";

vi.mock("@/hooks/useIsBillingEnabled", () => ({
  useIsBillingEnabled: () => true,
  useBillingStatus: () => ({ isBillingEnabled: true, isResolved: true }),
}));

// The balance is asked for three more times before it counts as unreadable:
// here without the seconds between.
vi.mock("@/services/org-team/org-wallet", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("@/services/org-team/org-wallet")>();
  return {
    ...actual,
    getOrgWalletQueryOptions: (
      ...args: Parameters<typeof actual.getOrgWalletQueryOptions>
    ) => {
      const { request, query } = actual.getOrgWalletQueryOptions(...args);
      return { request, query: { ...query, retryDelay: 0 } };
    },
  };
});

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(TODAY);
});

let balanceReads = 0;

afterEach(() => {
  balanceReads = 0;
  focusManager.setFocused(undefined);
  closeOrgBilling();
});

function usedBy(name: string | null, cents: number): TeamSpend {
  return {
    team_id: name === null ? null : `team-${name}`,
    team_name: name,
    includes_everyone: true,
    total_spent: cents,
    transaction_count: 1,
    people: [],
  };
}

function spendOf(...teams: TeamSpend[]): OrgSpend {
  return {
    view: "org",
    total_spent: teams.reduce((sum, team) => sum + team.total_spent, 0),
    transaction_count: teams.length,
    teams,
  };
}

// $1,770 in 30 days is $59 a day.
const SPEND = spendOf(usedBy("Sales", 100_000), usedBy("Platform", 77_000));
// The plan's last day is today, which ends in six hours.
const LAST_HOURS = new Date("2026-12-24T00:00:00Z");
const JUST_PASSED = new Date(TODAY.getTime() - 60_000);

function dollars(cents: number) {
  return (cents / 100).toLocaleString("en-US", {
    style: "currency",
    currency: "USD",
  });
}

const ENDED = {
  state: "ended",
  ends_at: LAST_DAY_DEC_20,
  full_access_until: LAST_DAY_DEC_20,
  seats: null,
  seats_in_use: null,
} satisfies Partial<OrgPlanResponse>;

async function planCard() {
  return within(
    await screen.findByRole("region", { name: "Your organization's plan" }),
  );
}

// A fact's words, once they have loaded: its value and the line under it.
async function fact(label: string) {
  const card = await planCard();
  await waitFor(() => expect(document.querySelector("[aria-busy]")).toBeNull());
  const name = card.getByText(label, { selector: "dt" });
  return [...(name.parentElement?.querySelectorAll("dd") ?? [])].map(
    (part) => part.textContent,
  );
}

describe("An organization's plan, for those who look after it", () => {
  it.each([
    ["the owner", NICHOLAS],
    ["a billing manager", PRIYA],
    ["an admin with billing", JONAS],
  ])(
    "tells %s the plan, seats, last day, balance and use",
    async (_, viewer) => {
      openOrgBilling({ viewer, plan: planOf(), spend: SPEND });

      const card = await planCard();
      expect(card.getByRole("heading", { name: "Team plan" })).toBeDefined();
      expect(card.getByText("Active")).toBeDefined();
      expect(card.getByText("Updated just now")).toBeDefined();
      expect(
        card.getByText(
          "Acme pays for everyone in it, so you don't need a plan of your own here.",
        ),
      ).toBeDefined();
      expect(await fact("Seats")).toEqual([
        "1 of 15 free",
        "5 members, 9 invited",
      ]);
      expect(
        card.getByRole("link", { name: "See members" }).getAttribute("href"),
      ).toBe("/settings/organization?tab=members");
      expect(await fact("Last day")).toEqual(["Jun 30, 2027", "In 6 months"]);
      await waitFor(async () =>
        expect(await fact("Credits left")).toEqual([
          "$2,174.40",
          "About 5 weeks at this pace",
        ]),
      );
      expect(await fact("Used this month")).toEqual([
        "$1,770.00",
        "Sales used the most",
      ]);
      expect(
        screen.getByText("What Acme has, where it went, and your own use."),
      ).toBeDefined();
      expect(
        screen.getByText(
          "Credits pay for workflow runs and paid tools. $1 is 100 credits. Chats use each person's allowance.",
        ),
      ).toBeDefined();
    },
  );

  it("tells an admin who sees the balance, once the server refuses it", async () => {
    const balanceAsked = vi.fn();
    openOrgBilling({
      viewer: NADIA,
      plan: planOf(),
      spend: SPEND,
      handlers: [
        http.get("*/api/credits", () => {
          balanceAsked();
          return HttpResponse.json({ detail: "Not allowed" }, { status: 403 });
        }),
      ],
    });

    await waitFor(async () =>
      expect(await fact("Credits left")).toEqual([
        "Shown to Nicholas, Priya and Jonas",
        "Only Acme's owner and billing managers see the balance. You see where it went, below.",
      ]),
    );
    expect(screen.queryByText("Used this month")).toBeNull();
    expect(balanceAsked).toHaveBeenCalled();
  });

  it("shows the balance while the members are still on their way", async () => {
    const members = Promise.withResolvers<void>();
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(),
      spend: SPEND,
      handlers: [
        http.get("*/api/orgs/:orgId/members", async () => {
          await members.promise;
          return HttpResponse.json(PEOPLE);
        }),
      ],
    });
    try {
      const card = await planCard();
      expect(await card.findByText("$2,174.40")).toBeDefined();
      expect(card.queryByText("1 of 15 free")).toBeNull();
    } finally {
      members.resolve();
    }
    expect(await screen.findByText("1 of 15 free")).toBeDefined();
  });

  it("names three who see the balance, then counts", async () => {
    const more = ["Ines Costa", "Karl Berg"].map((name) => ({
      ...PRIYA,
      user_id: name,
      name,
    }));
    openOrgBilling({
      viewer: NADIA,
      plan: planOf(),
      people: [...PEOPLE, ...more],
    });

    expect((await fact("Credits left"))[0]).toBe(
      "Shown to Nicholas, Priya, Jonas and 2 others",
    );
  });

  const SEATS: [
    string,
    Partial<OrgPlanResponse>,
    OrgMemberResponse[],
    string[],
  ][] = [
    [
      "nobody is invited",
      { seats_in_use: 5 },
      PEOPLE,
      ["10 of 15 free", "5 members"],
    ],
    [
      "none is free",
      { seats: 14 },
      PEOPLE,
      ["None of 14 free", "5 members, 9 invited"],
    ],
    [
      "more are in use than it has",
      { seats: 10 },
      PEOPLE,
      ["None of 10 free", "14 in use: 5 members, 9 invited"],
    ],
    [
      "the owner is alone",
      { seats_in_use: 1 },
      [NICHOLAS],
      ["14 of 15 free", "1 member"],
    ],
  ];
  it.each(SEATS)("counts the seats when %s", async (_, plan, people, words) => {
    openOrgBilling({ viewer: NICHOLAS, plan: planOf(plan), people });
    expect(await fact("Seats")).toEqual(words);
  });

  const BALANCES: [
    string,
    number,
    OrgSpend,
    Partial<OrgPlanResponse>,
    string | null,
  ][] = [
    [
      "it is all gone",
      0,
      SPEND,
      {},
      "Workflow runs are stopped until AutoGPT adds more",
    ],
    ["the plan is over and none are left", 0, SPEND, ENDED, null],
    [
      "the plan was canceled and none are left",
      0,
      SPEND,
      { state: "canceled", ends_at: null, full_access_until: null },
      null,
    ],
    [
      "nothing was used",
      217_440,
      spendOf(),
      {},
      "Nothing used in the last 30 days",
    ],
    [
      "it outlasts the plan",
      5_000_000,
      SPEND,
      {},
      "Enough for the rest of the plan at this pace",
    ],
    [
      "it lasts for months",
      2_000_000,
      SPEND,
      { ends_at: null },
      "About 11 months at this pace",
    ],
    ["it lasts for days", 59_000, SPEND, {}, "About 10 days at this pace"],
    [
      "it lasts for hours",
      3_000,
      SPEND,
      { ends_at: null },
      "Less than a day at this pace",
    ],
    [
      "it won't last the plan's last six hours",
      1_000,
      SPEND,
      { ends_at: LAST_HOURS },
      "Less than a day at this pace",
    ],
    [
      "it lasts longer than the plan's last six hours",
      2_000,
      SPEND,
      { ends_at: LAST_HOURS },
      "Enough for the rest of the plan at this pace",
    ],
    [
      "the plan's end has just passed",
      1_000,
      SPEND,
      { ends_at: JUST_PASSED },
      "Less than a day at this pace",
    ],
  ];
  it.each(BALANCES)(
    "says how long the credits last when %s",
    async (_, credits, spend, plan, line) => {
      openOrgBilling({
        viewer: NICHOLAS,
        plan: planOf(plan),
        spend,
        handlers: [
          http.get("*/api/credits", () => HttpResponse.json({ credits })),
        ],
      });
      await waitFor(async () => {
        const [amount, said = null] = await fact("Credits left");
        expect(amount).toBe(dollars(credits));
        expect(said).toBe(line);
      });
    },
  );

  it("asks for the balance and the charges as the organization", async () => {
    const askedAs: Record<string, (string | null)[]> = {};
    function asked(route: string, answer: Record<string, unknown>) {
      return http.get(route, ({ request }) => {
        (askedAs[route] ??= []).push(request.headers.get(ORG_HEADER_NAME));
        return HttpResponse.json(answer);
      });
    }
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(),
      handlers: [
        asked("*/api/credits", { credits: 5_000 }),
        asked("*/api/credits/transactions", {
          view: "org",
          transactions: [],
          next_cursor: null,
        }),
      ],
    });
    await screen.findByText("$50.00", { selector: "dd" });
    await screen.findByText("No transactions yet.");

    expect(new Set(askedAs["*/api/credits"])).toEqual(new Set([ACME.id]));
    expect(new Set(askedAs["*/api/credits/transactions"])).toEqual(
      new Set([ACME.id]),
    );
  });

  it("opens the email on credits when none are left", async () => {
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(),
      spend: SPEND,
      handlers: [
        http.get("*/api/credits", () => HttpResponse.json({ credits: 0 })),
      ],
    });
    await screen.findByText("$0.00", { selector: "dd" });
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Email AutoGPT" }));

    expect(
      await screen.findByRole("radio", { name: "More credits" }),
    ).toHaveProperty("checked", true);
  });

  it("with none left and the plan over, still opens the email its button names", async () => {
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(ENDED),
      handlers: [
        http.get("*/api/credits", () => HttpResponse.json({ credits: 0 })),
      ],
    });
    await waitFor(async () =>
      expect(await fact("Credits left")).toEqual(["$0.00"]),
    );
    const user = userEvent.setup();
    await user.click(screen.getByRole("tab", { name: "Your use" }));
    await user.click(
      await screen.findByRole("button", { name: "Email AutoGPT to renew" }),
    );

    expect(
      await screen.findByRole("radio", { name: "More time" }),
    ).toHaveProperty("checked", true);
  });

  it("forgets that none were left once the server refuses the balance", async () => {
    openOrgBilling({
      viewer: PRIYA,
      plan: planOf(),
      spend: SPEND,
      handlers: [
        http.get("*/api/credits", () => {
          balanceReads += 1;
          return balanceReads === 1
            ? HttpResponse.json({ credits: 0 })
            : HttpResponse.json({ detail: "Not allowed" }, { status: 403 });
        }),
      ],
    });
    await screen.findByText("$0.00", { selector: "dd" });

    act(() => {
      focusManager.setFocused(false);
      focusManager.setFocused(true);
    });
    await waitFor(() =>
      expect(screen.queryByText("$0.00", { selector: "dd" })).toBeNull(),
    );
    expect(balanceReads).toBeGreaterThan(1);
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Email AutoGPT" }));

    expect(
      await screen.findByRole("radio", { name: "More seats" }),
    ).toHaveProperty("checked", true);
  });

  const USES: [string, OrgSpend, string[]][] = [
    ["nothing", spendOf(), ["$0.00", "Nothing yet"]],
    ["one team", spendOf(usedBy("Sales", 500)), ["$5.00", "All in Sales"]],
    [
      "mostly the organization's own work",
      spendOf(usedBy(null, 500), usedBy("Sales", 100)),
      ["$6.00", "Company-wide used the most"],
    ],
    [
      "the organization's own work alone",
      spendOf(usedBy(null, 500)),
      ["$5.00", "All company-wide"],
    ],
  ];
  it.each(USES)("says who used %s this month", async (_, spend, words) => {
    openOrgBilling({ viewer: NICHOLAS, plan: planOf(), spend });
    expect(await fact("Used this month")).toEqual(words);
  });

  it("keeps the plan on screen while the balance can't be read, and reads it again", async () => {
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(),
      spend: SPEND,
      handlers: [
        http.get("*/api/credits", () =>
          HttpResponse.json({ detail: "down" }, { status: 503 }),
        ),
      ],
    });

    const card = await planCard();
    const retry = await card.findByRole("button", {
      name: "Try again: credits left",
    });
    expect(card.getByText("Couldn't load")).toBeDefined();
    expect(card.getByText("1 of 15 free")).toBeDefined();

    server.use(
      http.get("*/api/credits", () => HttpResponse.json({ credits: 5_000 })),
    );
    await userEvent.setup().click(retry);
    expect(await card.findByText("$50.00")).toBeDefined();
  });

  it("offers a retry when the plan can't be read, beside the charges", async () => {
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(),
      handlers: [
        http.get("*/api/orgs/:orgId/plan", () =>
          HttpResponse.json({ detail: "down" }, { status: 503 }),
        ),
      ],
    });

    expect(
      await screen.findByRole("button", { name: "Try Again" }),
    ).toBeDefined();
    expect(screen.getByRole("tab", { name: "Acme" })).toBeDefined();
    expect(
      await screen.findByRole("region", { name: "Latest charges" }),
    ).toBeDefined();
  });
});

describe("An organization's plan that needs something", () => {
  const ATTENTION: [string, OrgPlanResponse, string, string, string][] = [
    [
      "about to end",
      planOf({
        ends_at: LAST_DAY_DEC_31,
        full_access_until: LAST_DAY_DEC_31,
      }),
      "Ends Dec 31",
      "Acme's plan ends in 8 days. After Thu, Dec 31, workflows and chats are read-only until it's renewed. Nothing is deleted.",
      "Email AutoGPT to renew",
    ],
    [
      "in its grace days",
      planOf({
        ...ENDED,
        state: "grace",
        full_access_until: new Date("2026-12-31T00:00:00Z"),
      }),
      "Ended",
      "The plan ended on Dec 20. Everything works until Dec 30. After that, workflows and chats are read-only until it's renewed.",
      "Email AutoGPT to renew",
    ],
    [
      "ended",
      planOf(ENDED),
      "Ended",
      "Acme's plan ended on Dec 20. Workflows and chats are read-only until it's renewed. Nothing was deleted.",
      "Email AutoGPT to renew",
    ],
    [
      "canceled",
      planOf({ ...ENDED, state: "canceled", ends_at: null }),
      "Canceled",
      "Acme's plan was canceled. Running workflows and chatting on AutoGPT's models need a new one. Chats on your own AI connection don't.",
      "Email AutoGPT to start a new one",
    ],
    [
      "missing",
      planOf({ ...ENDED, state: "none", tier: null, ends_at: null }),
      "Inactive",
      "Running workflows and chatting on AutoGPT's models need a plan for Acme. A plan of your own doesn't count here. Chats on your own AI connection don't.",
      "Email AutoGPT to set one up",
    ],
  ];
  it.each(ATTENTION)(
    "says so when it is %s, with the one button in the card",
    async (_, plan, badge, message, button) => {
      openOrgBilling({ viewer: NICHOLAS, plan });

      const card = await planCard();
      expect(card.getByText(badge)).toBeDefined();
      expect(card.getByText(message)).toBeDefined();
      expect(
        card.getByText("Opens already written, to sales@agpt.co."),
      ).toBeDefined();
      await screen.findByRole("tab", { name: "Acme" });
      expect(screen.getAllByRole("button", { name: /^Email/ })).toHaveLength(1);

      await userEvent.setup().click(card.getByRole("button", { name: button }));
      expect(await screen.findByRole("dialog")).toBeDefined();
    },
  );

  it("opens the email once the members it counts are here", async () => {
    const members = Promise.withResolvers<void>();
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(ENDED),
      handlers: [
        http.get("*/api/orgs/:orgId/members", async () => {
          await members.promise;
          return HttpResponse.json(PEOPLE);
        }),
      ],
    });
    try {
      const renew = (await planCard()).getByRole("button", {
        name: "Email AutoGPT to renew",
      });
      await userEvent.setup().click(renew);
      await waitFor(() =>
        expect(
          screen
            .getByRole("button", { name: "Email AutoGPT to renew" })
            .hasAttribute("disabled"),
        ).toBe(true),
      );
      expect(screen.queryByRole("dialog")).toBeNull();
    } finally {
      members.resolve();
    }
    expect(await screen.findByRole("dialog")).toBeDefined();
  });

  it("keeps the plan and its button when reading it again fails", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    vi.setSystemTime(TODAY);
    openOrgBilling({ viewer: NICHOLAS, plan: planOf(ENDED) });
    await planCard();

    let failures = 0;
    server.use(
      http.get("*/api/orgs/:orgId/plan", () => {
        failures += 1;
        return HttpResponse.json({ detail: "down" }, { status: 503 });
      }),
    );
    await act(() => vi.advanceTimersByTimeAsync(6 * 60_000));
    await waitFor(() => expect(failures).toBeGreaterThan(0));

    const card = await planCard();
    expect(
      card.getByRole("button", { name: "Email AutoGPT to renew" }),
    ).toBeDefined();
    expect(card.getByText(/^Updated \d+ min ago$/)).toBeDefined();
    expect(screen.queryByRole("button", { name: "Try Again" })).toBeNull();
  });

  it.each([
    ["2026-12-30T18:00:00Z", /plan ends tomorrow\./, "Tomorrow"],
    ["2026-12-31T18:00:00Z", /plan ends today\./, "Today"],
  ])("counts down to the last day at %s", async (now, message, line) => {
    vi.setSystemTime(new Date(now));
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf({ ends_at: LAST_DAY_DEC_31 }),
    });

    expect((await planCard()).getByText(message)).toBeDefined();
    expect(await fact("Last day")).toEqual(["Thu, Dec 31", line]);
  });

  it("counts the days everything still works after the last one", async () => {
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf({
        ends_at: LAST_DAY_DEC_31,
        full_access_until: new Date("2027-01-04T00:00:00Z"),
      }),
    });
    expect(
      (await planCard()).getByText(
        /plan ends in 8 days\. After Sun, Jan 3, 2027, workflows and chats are read-only/,
      ),
    ).toBeDefined();
  });

  it("lists what stopped and what is kept once it has ended", async () => {
    openOrgBilling({ viewer: NICHOLAS, plan: planOf(ENDED), spend: SPEND });

    const card = await planCard();
    expect(await fact("People")).toEqual([
      "5 members",
      "Everyone keeps their place",
    ]);
    expect(await fact("Last day")).toEqual(["Dec 20", "3 days ago"]);
    expect((await fact("Credits left"))[1]).toBe("Not spent while it's ended");
    expect(
      within(card.getByRole("list", { name: "Stopped until it's renewed" }))
        .getAllByRole("listitem")
        .map((item) => item.textContent),
    ).toEqual([
      "Workflow runs and schedules",
      "New chats and new messages",
      "Inviting people",
    ]);
    expect(
      within(card.getByRole("list", { name: "Kept" }))
        .getAllByRole("listitem")
        .map((item) => item.textContent),
    ).toEqual([
      "Every workflow, chat and file",
      "All 5 members, their teams and roles",
      "Schedules, which start again by themselves",
    ]);
  });

  it("leaves out the last day and the lists once it is canceled", async () => {
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf({ ...ENDED, state: "canceled", ends_at: null }),
    });

    expect((await fact("People"))[0]).toBe("5 members");
    expect(screen.queryByText("Last day")).toBeNull();
    expect(screen.queryByRole("list", { name: "Kept" })).toBeNull();
  });

  it("without a plan shows the plan alone, and the one seat", async () => {
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf({ ...ENDED, state: "none", tier: null, ends_at: null }),
      people: [NICHOLAS],
    });

    expect(await fact("Seats")).toEqual([
      "1, yours",
      "Nobody can be invited until there's a plan.",
    ]);
    expect(screen.queryByText("Credits left")).toBeNull();
    expect(screen.queryByRole("region", { name: "Latest charges" })).toBeNull();
    expect(
      await screen.findByText(
        "A plan of your own lives in your personal account.",
      ),
    ).toBeDefined();
  });

  it("where no plan is needed says so, and nothing about seats or money", async () => {
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf({ state: "not_required", tier: null, ends_at: null }),
    });

    const card = await planCard();
    expect(card.getByRole("heading", { name: "No plan needed" })).toBeDefined();
    expect(
      card.getByText(
        "Everyone in Acme can run workflows and chat without a plan on this server.",
      ),
    ).toBeDefined();
    expect(card.queryByText("Seats")).toBeNull();
    expect(screen.queryByRole("button", { name: /^Email/ })).toBeNull();
  });

  it("reads the plan again once full access stops, on a page left open", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    vi.setSystemTime(new Date("2027-01-05T12:00:00Z"));
    const grace = planOf({
      ...ENDED,
      state: "grace",
      full_access_until: new Date("2027-01-05T12:02:00Z"),
    });
    openOrgBilling({ viewer: NICHOLAS, plan: grace });
    expect(await screen.findByText(/Everything works until/)).toBeDefined();
    server.use(
      http.get("*/api/orgs/:orgId/plan", () =>
        HttpResponse.json({ ...grace, state: "ended" }),
      ),
    );

    await vi.advanceTimersByTimeAsync(2 * 60_000 + 2_000);

    expect(await screen.findByText(/Nothing was deleted\./)).toBeDefined();
  });
});

describe("The two sides of an organization's Billing", () => {
  it("opens the viewer's allowance on Your use, and names the side in the address", async () => {
    openOrgBilling({ viewer: NICHOLAS, plan: planOf() });
    const user = userEvent.setup();

    await user.click(await screen.findByRole("tab", { name: "Your use" }));
    const allowance = within(
      await screen.findByRole("region", { name: "Your allowance" }),
    );
    expect(allowance.getByText("Plenty left")).toBeDefined();
    expect(allowance.getByText("34% used · Resets in 9h 16m")).toBeDefined();
    expect(allowance.getByText("21% used · Resets Sun, 6:00 PM")).toBeDefined();
    await expectAddress("?tab=you");

    await user.click(screen.getByRole("tab", { name: "Acme" }));
    await expectAddress("");
    expect(await planCard()).toBeDefined();
  });

  it.each([
    ["?tab=you", "Your use"],
    ["?tab=subscription", "Acme"],
    ["", "Acme"],
  ])("opens %s on %s", async (search, side) => {
    openOrgBilling({ viewer: NICHOLAS, plan: planOf(), search });
    const tab = await screen.findByRole("tab", { name: side });
    expect(tab.getAttribute("data-state")).toBe("active");
  });

  it("says a person without a limit has none", async () => {
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(),
      search: "?tab=you",
      handlers: [
        http.get("*/api/chat/usage", () =>
          HttpResponse.json({ tier: "BUSINESS", daily: null, weekly: null }),
        ),
      ],
    });
    expect(await screen.findByText("No usage limit")).toBeDefined();
  });

  it("keeps the email within reach there while the plan needs something", async () => {
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(ENDED),
      search: "?tab=you",
    });
    await userEvent
      .setup()
      .click(
        await screen.findByRole("button", { name: "Email AutoGPT to renew" }),
      );
    expect(
      await screen.findByRole("dialog", {
        name: "Email AutoGPT to renew Acme's plan",
      }),
    ).toBeDefined();
  });

  it("says there too when the plan can't be read", async () => {
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(),
      search: "?tab=you",
      handlers: [
        http.get("*/api/orgs/:orgId/plan", () =>
          HttpResponse.json({ detail: "down" }, { status: 503 }),
        ),
      ],
    });
    expect(
      await screen.findByRole("button", { name: "Try Again" }),
    ).toBeDefined();
  });

  it("shows no allowance once the plan has ended", async () => {
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(ENDED),
      search: "?tab=you",
    });
    expect(
      await screen.findByText(
        "A plan of your own lives in your personal account.",
      ),
    ).toBeDefined();
    expect(screen.queryByRole("region", { name: "Your allowance" })).toBeNull();
  });

  it("calls a long name the organization in the tab and the sentence", async () => {
    const name = "Northwind Traders International Holdings";
    openOrgBilling({ viewer: NICHOLAS, plan: planOf() });
    act(() =>
      useOrgTeamStore.setState({ orgs: [PERSONAL, { ...ACME, name }] }),
    );

    expect(
      await screen.findByRole("tab", { name: "Organization" }),
    ).toBeDefined();
    expect(
      screen.getByText(
        "What your organization has, where it went, and your own use.",
      ),
    ).toBeDefined();
    expect(
      (await planCard()).getByText(new RegExp(`^${name} pays for everyone`)),
    ).toBeDefined();
  });
});

describe("A member's Billing", () => {
  it("is one page: who pays, their allowance and their charges", async () => {
    openOrgBilling({ viewer: SAM, plan: planForMember() });

    expect(
      await screen.findByText(
        "Acme pays for you here, so you don't need a plan of your own. Nicholas looks after the plan.",
      ),
    ).toBeDefined();
    expect(
      await screen.findByRole("region", { name: "Your allowance" }),
    ).toBeDefined();
    expect(
      await screen.findByRole("region", { name: "Your charges" }),
    ).toBeDefined();
    expect(screen.queryByRole("tab")).toBeNull();
    expect(screen.queryByText("Seats")).toBeNull();
    expect(screen.queryByText("Credits left")).toBeNull();
  });

  it("says when the plan has ended", async () => {
    openOrgBilling({ viewer: SAM, plan: planForMember(ENDED) });

    expect(
      (await planCard()).getByText(/^Acme's plan ended on Dec 20\./),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: /^Email/ })).toBeNull();
    expect(screen.queryByRole("region", { name: "Your allowance" })).toBeNull();
  });
});
