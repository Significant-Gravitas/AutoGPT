import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { OrgSpend } from "@/app/api/__generated__/models/orgSpend";
import { screen, within } from "@/tests/integrations/test-utils";
import { planOf } from "@/tests/integrations/org-plan";

import {
  closeOrgBilling,
  expectAddress,
  LAST_DAY_DEC_20,
  LAST_DAY_DEC_31,
  NADIA,
  NICHOLAS,
  openOrgBilling,
  PRIYA,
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

const ENDED = {
  state: "ended",
  ends_at: LAST_DAY_DEC_20,
  full_access_until: LAST_DAY_DEC_20,
  seats: null,
  seats_in_use: null,
} satisfies Partial<OrgPlanResponse>;

function person(id: string, isYou: boolean, cents: number) {
  return {
    user_id: id,
    name: id,
    is_you: isYou,
    total_spent: cents,
    transaction_count: 1,
  };
}

// Nicholas's own $65.70 among his organization's $75.70.
const SPEND: OrgSpend = {
  view: "org",
  total_spent: 7_570,
  transaction_count: 3,
  teams: [
    {
      team_id: null,
      team_name: null,
      includes_everyone: true,
      total_spent: 4_120,
      transaction_count: 1,
      people: [person("Nicholas", true, 4_120)],
    },
    {
      team_id: "team-platform",
      team_name: "Platform",
      includes_everyone: true,
      total_spent: 3_450,
      transaction_count: 2,
      people: [person("Nicholas", true, 2_450), person("Lee", false, 1_000)],
    },
  ],
};

async function yourUse() {
  return screen.findByRole("button", { name: /^Your use/ });
}

function comesBefore(one: Element, other: Element) {
  return Boolean(
    one.compareDocumentPosition(other) & Node.DOCUMENT_POSITION_FOLLOWING,
  );
}

describe("Your own use on an organization's Billing", () => {
  it.each([
    ["the owner", NICHOLAS],
    ["an admin", NADIA],
    ["a billing manager", PRIYA],
  ])("is the first card for %s, and opens their side", async (_, viewer) => {
    openOrgBilling({ viewer, plan: planOf(), spend: SPEND });

    const card = await yourUse();
    expect(card.textContent).toBe(
      "Your useToday34% used · Resets in 9h 16mThis week21% used · Resets Sun, 6:00 PMThis month$65.70",
    );
    expect(
      comesBefore(
        card,
        await screen.findByRole("region", { name: "Your organization's plan" }),
      ),
    ).toBe(true);

    await userEvent.setup().click(card);
    expect(
      screen.getByRole("tab", { name: "Your use" }).getAttribute("data-state"),
    ).toBe("active");
    await expectAddress("?tab=you");
    const work = within(
      await screen.findByRole("region", { name: "What your work used" }),
    );
    expect(
      await work.findByText("$65.70 this month. Acme pays, not you."),
    ).toBeDefined();
    expect(
      work.getAllByTestId("spend-name").map((name) => name.textContent),
    ).toEqual(["Acme", "Platform"]);
  });

  const ATTENTION: [string, OrgPlanResponse, boolean][] = [
    ["is about to end", planOf({ ends_at: LAST_DAY_DEC_31 }), true],
    ["is in its grace days", planOf({ ...ENDED, state: "grace" }), true],
    ["has ended", planOf(ENDED), false],
    [
      "was canceled",
      planOf({ ...ENDED, state: "canceled", ends_at: null }),
      false,
    ],
  ];
  it.each(ATTENTION)(
    "comes after a plan that %s, with what still counts",
    async (_, plan, hasAllowance) => {
      openOrgBilling({ viewer: NICHOLAS, plan, spend: SPEND });

      const card = await yourUse();
      expect(
        comesBefore(
          await screen.findByRole("region", {
            name: "Your organization's plan",
          }),
          card,
        ),
      ).toBe(true);
      expect(card.textContent?.includes("Today")).toBe(hasAllowance);
      expect(card.textContent).toMatch(/This month\$65\.70$/);
    },
  );

  const NO_PLAN = planOf({
    ...ENDED,
    state: "none",
    tier: null,
    ends_at: null,
  });

  it("is left out without a plan where nothing was ever spent", async () => {
    openOrgBilling({ viewer: NICHOLAS, plan: NO_PLAN });
    await screen.findByRole("heading", { name: "No plan yet" });
    // Shows once it is known that there is no earlier spend.
    await screen.findByText(
      "A plan of your own lives in your personal account.",
    );
    expect(screen.queryByRole("button", { name: /^Your use/ })).toBeNull();
  });

  it("stays without a plan where something was spent, with the month alone", async () => {
    openOrgBilling({ viewer: NICHOLAS, plan: NO_PLAN, spend: SPEND });
    expect((await yourUse()).textContent).toBe("Your useThis month$65.70");
  });

  it("doesn't call it $0.00 when this month's spend can't be read", async () => {
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(),
      handlers: [
        http.get("*/api/orgs/:orgId/spend", () =>
          HttpResponse.json({ detail: "down" }, { status: 503 }),
        ),
      ],
    });
    expect((await yourUse()).textContent).toMatch(/This monthCouldn't load$/);
  });

  it.each([
    [
      "No usage limit",
      HttpResponse.json({ tier: "BUSINESS", daily: null, weekly: null }),
    ],
    [
      "Couldn't load your allowance",
      HttpResponse.json({ detail: "down" }, { status: 503 }),
    ],
  ])("says %s in the bars' place", async (words, answer) => {
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(),
      spend: SPEND,
      handlers: [http.get("*/api/chat/usage", () => answer.clone())],
    });
    expect((await yourUse()).textContent).toBe(
      `Your use${words}This month$65.70`,
    );
  });

  it("says $0.00 to someone who used nothing", async () => {
    openOrgBilling({ viewer: NICHOLAS, plan: planOf() });
    expect((await yourUse()).textContent).toMatch(/This month\$0\.00$/);
  });
});
