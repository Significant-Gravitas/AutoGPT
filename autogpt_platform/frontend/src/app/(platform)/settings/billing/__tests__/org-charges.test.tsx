import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgSpend } from "@/app/api/__generated__/models/orgSpend";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { server } from "@/mocks/mock-server";
import { screen, waitFor, within } from "@/tests/integrations/test-utils";
import { planOf } from "@/tests/integrations/org-plan";

import {
  run,
  topUp,
} from "../components/AutomationCreditsTab/TransactionHistoryCard/__tests__/fixtures";
import {
  closeOrgBilling,
  findCharges,
  LAST_DAY_DEC_20,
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

afterEach(() => {
  closeOrgBilling();
  vi.unstubAllEnvs();
});

function usedBy(
  { user_id, name }: OrgMemberResponse,
  isYou: boolean,
): OrgSpend {
  const spent = { total_spent: 71, transaction_count: 1 };
  return {
    view: "org",
    ...spent,
    teams: [
      {
        team_id: "team-growth",
        team_name: "Growth",
        includes_everyone: true,
        ...spent,
        people: [{ user_id, name, is_you: isYou, ...spent }],
      },
    ],
  };
}

// The viewer has used credits, so the list is of the days picked.
function openUsed(args: Parameters<typeof openOrgBilling>[0]) {
  return openOrgBilling({ spend: usedBy(args.viewer, true), ...args });
}

const samsRun = {
  ...run,
  id: "execution:sams-run",
  transaction_key: "execution:sams-run",
  usage_execution_id: "sams-run",
  transaction_time: "2026-12-23T16:42:00Z",
  amount: -71,
  agent_name: "Lead enrichment",
  library_agent_id: "lead-enrichment",
  execution_status: "COMPLETED",
  initiated_by_user_id: SAM.user_id,
  initiated_by_name: SAM.name,
  initiated_by_you: false,
  team_id: "team-growth",
  team_name: "Growth",
  charges: [
    { ...run.charges[0], block_name: "AITextGeneratorBlock" },
    run.charges[1],
  ],
};

const seenByOthers = {
  execution_available: false,
  execution_status: null,
  execution_started_at: null,
};

const withheldRun = {
  ...samsRun,
  ...seenByOthers,
  agent_name: null,
  library_agent_id: null,
  usage_execution_id: null,
  usage_graph_id: null,
  execution_graph_version: null,
  details_hidden: true,
  charges: run.charges.map((charge) => ({ ...charge, block_name: null })),
};

const granted = {
  ...topUp,
  id: "transaction:grant",
  transaction_key: "grant",
  transaction_type: "GRANT",
  transaction_time: "2026-11-18T16:05:00Z",
  amount: 250_000,
  initiated_by_user_id: "autogpt-staff",
  initiated_by_name: null,
  initiated_by_you: false,
};

// The history as the server answers it, and what it was asked.
function chargesOf(view: string, transactions: unknown[]) {
  const asked: URLSearchParams[] = [];
  const handler = http.get("*/api/credits/transactions", ({ request }) => {
    const query = new URL(request.url).searchParams;
    asked.push(query);
    const isSecondPage = query.get("cursor") === "older";
    return HttpResponse.json({
      view,
      transactions: isSecondPage
        ? [{ ...samsRun, id: "older-run", agent_name: "Older run" }]
        : transactions,
      next_cursor: transactions.length > 5 && !isSecondPage ? "older" : null,
    });
  });
  return { asked, handler };
}

function rows() {
  return screen
    .getAllByTestId("charged-to")
    .map((line) => line.closest("button")?.textContent);
}

describe("The charges of an organization, by who reads them", () => {
  it.each([
    ["an administrator outside the organization", null, ""],
    ["somebody in the organization", PRIYA.name, "Priya Shah"],
  ])(
    "doesn't name AutoGPT on somebody's own server, where %s gave credits",
    async (_who, name, giver) => {
      const { handler } = chargesOf("org", [
        { ...granted, initiated_by_name: name },
      ]);
      openUsed({ viewer: NICHOLAS, plan: planOf(), handlers: [handler] });

      const card = await findCharges("Latest charges");
      expect(card.getByText("Credits granted")).toBeDefined();
      expect(card.getByTestId("charged-to").textContent).toBe(giver);
    },
  );

  it("shows the owner every charge with its person and team, or as company-wide", async () => {
    vi.stubEnv("NEXT_PUBLIC_BEHAVE_AS", "CLOUD");
    const { handler } = chargesOf("org", [
      { ...samsRun, ...seenByOthers },
      {
        ...samsRun,
        id: "own",
        agent_name: "Company goals tracker",
        transaction_time: "2026-12-22T15:05:00Z",
        amount: -150,
        initiated_by_user_id: NICHOLAS.user_id,
        initiated_by_name: NICHOLAS.name,
        initiated_by_you: true,
        team_id: null,
        team_name: null,
      },
      {
        ...samsRun,
        ...seenByOthers,
        id: "left",
        agent_name: null,
        transaction_time: "2026-12-21T15:05:00Z",
        initiated_by_name: null,
        team_name: null,
      },
      {
        ...samsRun,
        ...seenByOthers,
        id: "step",
        activity_type: "block_usage",
        transaction_time: "2026-12-01T15:05:00Z",
        initiated_by_user_id: null,
        initiated_by_name: null,
      },
      granted,
    ]);
    openUsed({ viewer: NICHOLAS, plan: planOf(), handlers: [handler] });

    await findCharges("Latest charges");
    expect(rows()).toEqual([
      "Lead enrichmentSam Okafor · Growth · Today, 4:42 PMToday, 4:42 PM$0.71",
      "Company goals trackerNicholas Reed (you) · Company-wide · Yesterday, 3:05 PMYesterday, 3:05 PM$1.50",
      "Private workflowFormer member · A deleted team · Mon, 3:05 PMMon, 3:05 PM$0.71",
      "A step run by handGrowth · Dec 1, 3:05 PMDec 1, 3:05 PM$0.71",
      "Credits grantedAutoGPT · Nov 18, 4:05 PMNov 18, 4:05 PM+$2,500.00",
    ]);
  });

  it("calls a charge the same in its row and its receipt", async () => {
    const unnamed = { ...samsRun, id: "unnamed", agent_name: null };
    const step = {
      ...samsRun,
      id: "step",
      activity_type: "block_usage",
      usage_execution_id: null,
    };
    const { handler } = chargesOf("org", [unnamed, step]);
    openOrgBilling({ viewer: NICHOLAS, plan: planOf(), handlers: [handler] });
    const user = userEvent.setup();

    const card = await findCharges("Latest charges");
    for (const name of ["Private workflow", "A step run by hand"]) {
      await user.click(
        await card.findByRole("button", { name: new RegExp(`^${name}`) }),
      );
      expect(
        await screen.findByRole("region", { name: `${name} credit receipt` }),
      ).toBeDefined();
    }
    expect(screen.queryByText("Workflow unavailable")).toBeNull();
    expect(screen.queryByText("Direct block usage")).toBeNull();
  });

  it("shows a charge of nobody in particular without a dot in front", async () => {
    const { handler } = chargesOf("org", [
      { ...topUp, initiated_by_user_id: null, initiated_by_name: null },
    ]);
    openOrgBilling({ viewer: NICHOLAS, plan: planOf(), handlers: [handler] });

    const card = await findCharges("Latest charges");
    await card.findByRole("button", { name: /^Credits added/ });
    expect(rows()[0]).toMatch(/^Credits added(?! ·)/);
  });

  it("shows five, then the rest, then asks for older ones", async () => {
    const { asked, handler } = chargesOf(
      "org",
      Array.from({ length: 7 }, (_, index) => ({
        ...samsRun,
        id: `run-${index}`,
        agent_name: `Run ${index}`,
      })),
    );
    openUsed({ viewer: NADIA, plan: planOf(), handlers: [handler] });
    const user = userEvent.setup();

    const card = await findCharges("Latest charges");
    expect(rows()).toHaveLength(5);
    await user.click(card.getByRole("button", { name: "Show more" }));
    expect(rows()).toHaveLength(7);
    expect(asked).toHaveLength(1);

    await user.click(card.getByRole("button", { name: "Show more" }));
    expect(await screen.findByText("Older run")).toBeDefined();
    expect(asked.at(-1)?.get("cursor")).toBe("older");
    expect(card.queryByRole("button", { name: "Show more" })).toBeNull();
  });

  it("tells a billing manager the money, not what it was for", async () => {
    const { handler } = chargesOf("billing", [withheldRun]);
    openUsed({ viewer: PRIYA, plan: planOf(), handlers: [handler] });
    const user = userEvent.setup();

    const card = await findCharges("Latest charges");
    expect(
      card.getByText(
        "What a charge was for is shown only to the person who ran it, their team's admins, and the owner and admins.",
      ),
    ).toBeDefined();
    await user.click(card.getByRole("button", { name: /^Workflow run/ }));
    const receipt = within(
      screen.getByRole("region", { name: "Workflow run credit receipt" }),
    );
    expect(
      receipt.getByText(
        "Only the person who ran it, their team's admins, and the owner and admins see what it was for",
      ),
    ).toBeDefined();
    expect(receipt.queryByRole("link")).toBeNull();
  });

  it("opens a charge's receipt: its steps to an admin, its run to who ran it", async () => {
    const { handler } = chargesOf("org", [
      { ...samsRun, ...seenByOthers },
      { ...samsRun, id: "mine", agent_name: "My run", initiated_by_you: true },
    ]);
    openUsed({ viewer: NADIA, plan: planOf(), handlers: [handler] });
    const user = userEvent.setup();

    const card = await findCharges("Latest charges");
    const theirs = card.getByRole("button", { name: /^Lead enrichment/ });
    await user.click(theirs);
    expect(theirs.getAttribute("aria-expanded")).toBe("true");
    const receipt = within(
      screen.getByRole("region", { name: "Lead enrichment credit receipt" }),
    );
    expect(
      receipt.getByText("Only the person who ran it can open the run"),
    ).toBeDefined();
    await user.click(
      receipt.getByRole("button", { name: "Show charge entries" }),
    );
    expect(receipt.getByText("Block usage · AI Text Generator")).toBeDefined();

    await user.click(card.getByRole("button", { name: /^My run/ }));
    expect(
      screen.getByRole("link", { name: "View task" }).getAttribute("href"),
    ).toBe(
      "/library/agents/lead-enrichment?activeTab=runs&activeItem=sams-run",
    );
    await user.click(card.getByRole("button", { name: /^My run/ }));
    expect(screen.queryByRole("region", { name: /receipt$/ })).toBeNull();
  });

  it("asks for the days of the card above, and for the viewer's own beside it", async () => {
    const { asked, handler } = chargesOf("org", [samsRun]);
    openUsed({ viewer: NICHOLAS, plan: planOf(), handlers: [handler] });
    const user = userEvent.setup();

    const latest = await findCharges("Latest charges");
    expect(latest.getByText("Dec 1 to 23 · Newest first")).toBeDefined();
    expect(Object.fromEntries(asked.at(-1) ?? [])).toEqual({
      transaction_count_limit: "25",
      from: "2026-12-01T00:00:00.000Z",
    });

    await user.click(
      (await screen.findAllByRole("button", { name: "Dec 1 to 23" }))[0],
    );
    await user.click(
      await screen.findByRole("menuitemradio", { name: "Last month" }),
    );
    await waitFor(() =>
      expect(Object.fromEntries(asked.at(-1) ?? [])).toEqual({
        transaction_count_limit: "25",
        from: "2026-11-01T00:00:00.000Z",
        transaction_time: "2026-11-30T23:59:59.999Z",
      }),
    );

    await user.click(screen.getByRole("tab", { name: "Your use" }));
    await findCharges("Your charges");
    expect(Object.fromEntries(asked.at(-1) ?? [])).toEqual({
      transaction_count_limit: "25",
      from: "2026-12-01T00:00:00.000Z",
      initiated_by_user_id: NICHOLAS.user_id,
    });
  });

  it("goes by who the server takes the viewer for, not by who is signed in", async () => {
    const { asked, handler } = chargesOf("org", [samsRun]);
    openUsed({
      viewer: NICHOLAS,
      plan: planOf(),
      search: "?tab=you",
      handlers: [handler],
      beforeRender: () =>
        useAuthStore.setState({
          user: { id: "user-staff", email: "staff@example.com" } as User,
        }),
    });
    await findCharges("Your charges");
    expect(asked.map((query) => query.get("initiated_by_user_id"))).toEqual([
      NICHOLAS.user_id,
    ]);
  });

  it("keeps the others' charges out while it can't be told who the viewer is", async () => {
    const { asked, handler } = chargesOf("org", [
      samsRun,
      {
        ...samsRun,
        id: "own-run",
        agent_name: "Invoice reader",
        initiated_by_user_id: NICHOLAS.user_id,
        initiated_by_name: NICHOLAS.name,
        initiated_by_you: true,
      },
    ]);
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(),
      search: "?tab=you",
      handlers: [
        handler,
        http.get("*/api/orgs/:orgId/spend", () =>
          HttpResponse.json({ detail: "down" }, { status: 503 }),
        ),
      ],
    });
    const card = await findCharges("Your charges");
    expect(card.getByText("Invoice reader")).toBeDefined();
    expect(card.queryByText("Lead enrichment")).toBeNull();
    expect(asked.at(-1)?.get("initiated_by_user_id")).toBeNull();
  });

  it("looks further back for the viewer's own while it can't be told who they are", async () => {
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(),
      search: "?tab=you",
      handlers: [
        http.get("*/api/credits/transactions", ({ request }) => {
          const isOlder = new URL(request.url).searchParams.has("cursor");
          return HttpResponse.json({
            view: "org",
            transactions: [
              isOlder
                ? {
                    ...samsRun,
                    id: "own-run",
                    agent_name: "Invoice reader",
                    initiated_by_you: true,
                  }
                : samsRun,
            ],
            next_cursor: isOlder ? null : "older",
          });
        }),
        http.get("*/api/orgs/:orgId/spend", () =>
          HttpResponse.json({ detail: "down" }, { status: 503 }),
        ),
      ],
    });
    const card = await findCharges("Your charges");
    expect(
      card.getByText("None of the newest charges were yours."),
    ).toBeDefined();

    await userEvent
      .setup()
      .click(card.getByRole("button", { name: "Show more" }));
    expect(await card.findByText("Invoice reader")).toBeDefined();
  });

  it("looks for no older charges of someone whose work never used anything", async () => {
    const { handler } = chargesOf(
      "org",
      Array.from({ length: 7 }, (_, index) => ({
        ...samsRun,
        id: `run-${index}`,
      })),
    );
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(),
      spend: usedBy(SAM, false),
      search: "?tab=you",
      handlers: [handler],
    });
    const card = await findCharges("Your charges");
    expect(card.getByText("No charges yet.")).toBeDefined();
    expect(
      card.getByText(
        "Charges for your work in this organization will appear here.",
      ),
    ).toBeDefined();
    expect(card.queryByRole("button", { name: "Show more" })).toBeNull();
  });

  it("says when there is none in the days picked", async () => {
    openUsed({
      viewer: NICHOLAS,
      plan: planOf(),
      handlers: [chargesOf("org", []).handler],
    });
    const card = await findCharges("Latest charges");
    expect(card.getByText("No charges from Dec 1 to 23.")).toBeDefined();
    expect(card.getByRole("button", { name: "Show earlier" })).toBeDefined();
  });

  it("says where the days end, and goes back to the start", async () => {
    const { asked, handler } = chargesOf("org", [samsRun]);
    openUsed({ viewer: NICHOLAS, plan: planOf(), handlers: [handler] });
    const user = userEvent.setup();

    const card = await findCharges("Latest charges");
    expect(card.getByText("That's all from Dec 1 to 23.")).toBeDefined();
    await user.click(card.getByRole("button", { name: "Show earlier" }));

    const all = await findCharges("Latest charges");
    expect(all.getByText("Mar 3 to Dec 23 · Newest first")).toBeDefined();
    expect(Object.fromEntries(asked.at(-1) ?? [])).toEqual({
      transaction_count_limit: "25",
    });
    expect(all.queryByText(/^That's all/)).toBeNull();
    expect(all.queryByRole("button", { name: "Show earlier" })).toBeNull();
    expect(document.activeElement?.getAttribute("aria-label")).toBe(
      "Latest charges",
    );
  });

  it("keeps the end of days that are over when it shows earlier ones", async () => {
    const { asked, handler } = chargesOf("org", [samsRun]);
    openUsed({ viewer: NICHOLAS, plan: planOf(), handlers: [handler] });
    const user = userEvent.setup();
    await findCharges("Latest charges");
    await user.click(
      (await screen.findAllByRole("button", { name: "Dec 1 to 23" }))[0],
    );
    await user.click(
      await screen.findByRole("menuitemradio", { name: "Last month" }),
    );
    await screen.findByText("Nov 1 to 30 · Newest first");
    const november = await findCharges("Latest charges");
    await user.click(november.getByRole("button", { name: "Show earlier" }));

    await screen.findByText("Mar 3 to Nov 30 · Newest first");
    const all = await findCharges("Latest charges");
    expect(all.queryByRole("button", { name: "Show earlier" })).toBeNull();
    expect(Object.fromEntries(asked.at(-1) ?? [])).toEqual({
      transaction_count_limit: "25",
      transaction_time: "2026-11-30T23:59:59.999Z",
    });
  });

  it("offers nothing earlier than the organization's first day", async () => {
    openUsed({
      viewer: NICHOLAS,
      plan: planOf(),
      madeAt: new Date("2026-12-03T00:00:00Z"),
      handlers: [chargesOf("org", [samsRun]).handler],
    });
    const card = await findCharges("Latest charges");
    await waitFor(() =>
      expect(card.queryByRole("button", { name: "Show earlier" })).toBeNull(),
    );
    expect(card.getByText("Lead enrichment")).toBeDefined();
  });

  it("speaks of days without a known beginning, and opens them the right way round", async () => {
    openUsed({
      viewer: NICHOLAS,
      plan: planOf(),
      handlers: [
        chargesOf("org", []).handler,
        http.get("*/api/orgs/:orgId", () =>
          HttpResponse.json({ detail: "down" }, { status: 503 }),
        ),
      ],
    });
    const user = userEvent.setup();
    await findCharges("Latest charges");
    await user.click(
      (await screen.findAllByRole("button", { name: "Dec 1 to 23" }))[0],
    );
    await user.click(
      await screen.findByRole("menuitemradio", { name: "Last month" }),
    );
    await screen.findByText("No charges from Nov 1 to 30.");
    await user.click(screen.getByRole("button", { name: "Show earlier" }));

    expect(await screen.findByText("No charges until Nov 30.")).toBeDefined();
    await user.click(screen.getByRole("button", { name: "Until Nov 30" }));
    await user.click(
      await screen.findByRole("menuitem", { name: "Choose dates" }),
    );
    const dialog = within(
      await screen.findByRole("dialog", { name: "Choose dates" }),
    );
    expect(dialog.getByLabelText<HTMLInputElement>("From").value).toBe(
      "2026-11-30",
    );
    expect(dialog.getByLabelText<HTMLInputElement>("To").value).toBe(
      "2026-11-30",
    );
  });

  it("says so only once the days are shown to their end", async () => {
    const { handler } = chargesOf(
      "org",
      Array.from({ length: 7 }, (_, index) => ({
        ...samsRun,
        id: `run-${index}`,
        agent_name: `Run ${index}`,
      })),
    );
    openUsed({ viewer: NICHOLAS, plan: planOf(), handlers: [handler] });
    const user = userEvent.setup();

    const card = await findCharges("Latest charges");
    expect(card.queryByText(/^That's all/)).toBeNull();
    await user.click(card.getByRole("button", { name: "Show more" }));
    expect(card.queryByText(/^That's all/)).toBeNull();
    await user.click(card.getByRole("button", { name: "Show more" }));
    expect(await card.findByText("That's all from Dec 1 to 23.")).toBeDefined();
  });

  it("narrows nothing where no credits were ever used", async () => {
    const { asked, handler } = chargesOf("org", [granted]);
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(),
      handlers: [handler],
    });
    await screen.findByText(/^When a workflow runs in Acme/);
    const card = await findCharges("Latest charges");
    expect(asked).toHaveLength(1);
    expect(card.getByText("Newest first")).toBeDefined();
    expect(await card.findByText("Credits granted")).toBeDefined();
    expect(card.queryByRole("button", { name: "Show earlier" })).toBeNull();
  });

  it("shows a member their own, by team", async () => {
    const { handler } = chargesOf("own", [
      { ...samsRun, initiated_by_you: true },
    ]);
    openUsed({ viewer: SAM, plan: planForMember(), handlers: [handler] });

    await findCharges("Your charges");
    expect(rows()).toEqual([
      "Lead enrichmentGrowth · Today, 4:42 PMToday, 4:42 PM$0.71",
    ]);
  });

  const EMPTY: [OrgSpend["view"], OrgMemberResponse, string][] = [
    [
      "own",
      SAM,
      "Charges for your work in this organization will appear here.",
    ],
    ["teams", SAM, "Charges for work in your teams will appear here."],
    [
      "org",
      NICHOLAS,
      "Credits added and charges in this organization will appear here.",
    ],
  ];
  it.each(EMPTY)(
    "says what the %s view would hold when empty",
    async (view, viewer, detail) => {
      openOrgBilling({
        viewer,
        plan: viewer.is_owner ? planOf() : planForMember(),
        spend: { view, total_spent: 0, transaction_count: 0, teams: [] },
        teams: [
          teamOf("team-growth", "Growth", { is_team_admin: view === "teams" }),
        ],
        handlers: [chargesOf(view, []).handler],
      });

      expect(await screen.findByText(detail)).toBeDefined();
      expect(screen.queryByRole("button", { name: "Show more" })).toBeNull();
    },
  );

  it("can be asked for again when it can't be read, and leaves the plan alone", async () => {
    openUsed({
      viewer: NICHOLAS,
      plan: planOf(),
      handlers: [
        http.get("*/api/credits/transactions", () =>
          HttpResponse.json({ detail: "down" }, { status: 503 }),
        ),
      ],
    });
    const retry = await screen.findByRole("button", { name: "Try Again" });
    expect(screen.getByText("Couldn't load the charges.")).toBeDefined();
    expect(screen.getByRole("heading", { name: "Team plan" })).toBeDefined();
    expect(
      document.querySelector('[data-slot="error-card-detail"]'),
    ).toBeNull();

    server.use(chargesOf("org", [granted]).handler);
    await userEvent.setup().click(retry);
    expect(await screen.findByText("Credits granted")).toBeDefined();
    await waitFor(() =>
      expect(document.activeElement).toBe(
        screen.getByRole("region", { name: "Latest charges" }),
      ),
    );
  });

  it("goes to a related charge past the first five", async () => {
    const parent = {
      ...samsRun,
      id: "parent",
      agent_name: "Parent run",
      usage_execution_id: "parent-run",
    };
    const others = Array.from({ length: 5 }, (_, index) => ({
      ...samsRun,
      id: `run-${index}`,
      agent_name: `Run ${index}`,
      usage_execution_id: `run-${index}`,
      parent_execution_id: index === 0 ? "parent-run" : null,
      parent_agent_name: index === 0 ? "Parent run" : null,
    }));
    const { handler } = chargesOf("org", [...others, parent]);
    openUsed({ viewer: SAM, plan: planOf(), handlers: [handler] });
    const user = userEvent.setup();

    const card = await findCharges("Latest charges");
    expect(card.queryByRole("button", { name: /^Parent run/ })).toBeNull();
    await user.click(card.getByRole("button", { name: /^Run 0/ }));
    const receipt = within(
      screen.getByRole("region", { name: "Run 0 credit receipt" }),
    );
    await user.click(receipt.getByRole("button", { name: /^Parent run/ }));

    expect(
      await screen.findByRole("region", { name: "Parent run credit receipt" }),
    ).toBeDefined();
  });

  it("gives credits that were granted a receipt without a note about a run", async () => {
    const { handler } = chargesOf("org", [granted]);
    openOrgBilling({ viewer: NICHOLAS, plan: planOf(), handlers: [handler] });

    const card = await findCharges("Latest charges");
    await userEvent
      .setup()
      .click(await card.findByRole("button", { name: /^Credits granted/ }));

    const receipt = within(
      await screen.findByRole("region", {
        name: "Credits granted credit receipt",
      }),
    );
    expect(receipt.getByText("Last activity")).toBeDefined();
    expect(receipt.queryByText(/open the run/)).toBeNull();
    expect(receipt.queryByText(/unavailable|Not in your library/)).toBeNull();
  });

  it("shows a run whose charges came to nothing as nothing", async () => {
    const { handler } = chargesOf("org", [{ ...samsRun, amount: 0 }]);
    openUsed({ viewer: NICHOLAS, plan: planOf(), handlers: [handler] });

    await findCharges("Latest charges");
    expect(rows()[0]).toMatch(/PM\$0\.00$/);
  });

  it("opens at the charges from their old address", async () => {
    const scrolledTo: (string | null)[] = [];
    const scroll = vi
      .spyOn(HTMLElement.prototype, "scrollIntoView")
      .mockImplementation(function scrolled(this: HTMLElement) {
        scrolledTo.push(this.getAttribute("aria-label"));
      });
    const { handler } = chargesOf("org", [granted]);
    openUsed({
      viewer: NICHOLAS,
      plan: planOf(),
      search: "?tab=automation-credits",
      handlers: [handler],
    });

    await waitFor(() => expect(scrolledTo).toEqual(["Latest charges"]));
    scroll.mockRestore();
  });

  it("stays to be read once the plan has ended", async () => {
    const { handler } = chargesOf("org", [samsRun]);
    openUsed({
      viewer: NICHOLAS,
      plan: planOf({
        state: "ended",
        ends_at: LAST_DAY_DEC_20,
        seats: null,
        seats_in_use: null,
      }),
      handlers: [handler],
    });

    expect(await screen.findByText("Lead enrichment")).toBeDefined();
  });
});
