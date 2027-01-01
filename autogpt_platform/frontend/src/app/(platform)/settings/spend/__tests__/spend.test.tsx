import userEvent from "@testing-library/user-event";
import { http, HttpResponse, type RequestHandler } from "msw";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";

import { getGetPlatformConfigMockHandler } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgSpend } from "@/app/api/__generated__/models/orgSpend";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { useOrgTeamStore } from "@/services/org-team/store";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import { act, screen, waitFor, within } from "@/tests/integrations/test-utils";
import { planOf } from "@/tests/integrations/org-plan";

import {
  closeOrgBilling,
  expectAddress,
  NADIA,
  NICHOLAS,
  openOrgBilling,
  PRIYA,
  SAM,
  teamOf,
  TODAY,
} from "../../billing/__tests__/org-billing-fixtures";
import SettingsSpendPage from "../page";

const navigation = vi.hoisted(() => ({
  replace: vi.fn(),
  notFound: vi.fn(() => {
    throw new Error("not found");
  }),
}));
vi.mock("next/navigation", () => {
  const router = { replace: navigation.replace, push: vi.fn() };
  return {
    useRouter: () => router,
    usePathname: () => "/settings/spend",
    useSearchParams: () => new URLSearchParams(),
    useParams: () => ({}),
    notFound: navigation.notFound,
  };
});

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(TODAY);
});

afterEach(() => {
  closeOrgBilling();
  navigation.replace.mockClear();
  navigation.notFound.mockClear();
});

function used(name: string, cents: number, isYou = false) {
  return {
    user_id: `user-${name.split(" ")[0].toLowerCase()}`,
    name,
    is_you: isYou,
    total_spent: cents,
    transaction_count: 1,
  };
}

function spendOf(view: OrgSpend["view"], viewer: OrgMemberResponse): OrgSpend {
  const seesOthers = view !== "own";
  const people = [
    used(viewer.name ?? "", 500, true),
    ...(seesOthers ? [used("Lee Chen", 1_500)] : []),
  ];
  const cents = people.reduce((sum, one) => sum + one.total_spent, 0);
  return {
    view,
    total_spent: cents,
    transaction_count: people.length,
    teams: [
      {
        team_id: "team-sales",
        team_name: "Sales",
        includes_everyone: seesOthers,
        total_spent: cents,
        transaction_count: people.length,
        people,
      },
    ],
  };
}

// Payments are off: there is no plan to have, and nothing about one is asked.
function openSpend({
  viewer,
  view,
  teams = [teamOf("team-sales", "Sales")],
  search,
  handlers = [],
}: {
  viewer: OrgMemberResponse;
  view: OrgSpend["view"];
  teams?: TeamResponse[];
  search?: string;
  handlers?: RequestHandler[];
}) {
  const askedOfPlan = vi.fn();
  const refuse = () => {
    askedOfPlan();
    return HttpResponse.json({ detail: "No plans here" }, { status: 404 });
  };
  openOrgBilling({
    viewer,
    plan: planOf({ state: "not_required" }),
    spend: spendOf(view, viewer),
    teams,
    search,
    page: <SettingsSpendPage />,
    handlers: [
      ...handlers,
      getGetPlatformConfigMockHandler({ payment_enabled: false }),
      http.get("*/api/orgs/:orgId/plan", refuse),
      http.get("*/api/credits", refuse),
      http.get("*/api/chat/usage", refuse),
    ],
  });
  return askedOfPlan;
}

describe("Spend, on an installation without Billing", () => {
  it.each([
    ["the owner", NICHOLAS, "org"],
    ["an admin", NADIA, "org"],
    ["a billing manager", PRIYA, "billing"],
  ] as const)(
    "shows %s where the credits went, and their own use beside it",
    async (_who, viewer, view) => {
      const askedOfPlan = openSpend({ viewer, view });

      expect(
        await screen.findByText("Where Acme's credits went, and your own use."),
      ).toBeDefined();
      expect(screen.getByRole("heading", { level: 1 }).textContent).toBe(
        "Spend",
      );
      expect(
        await screen.findByRole("region", { name: "Where the credits went" }),
      ).toBeDefined();
      expect(
        await screen.findByRole("region", { name: "Latest charges" }),
      ).toBeDefined();
      expect(screen.queryByText(/\bplan\b|allowance|renew/i)).toBeNull();
      expect(screen.queryByRole("button", { name: /^(Email|Ask)/ })).toBeNull();

      const user = userEvent.setup();
      await user.click(screen.getByRole("tab", { name: "Your use" }));
      await expectAddress("?tab=you");
      expect(
        await screen.findByRole("region", { name: "What your work used" }),
      ).toBeDefined();
      expect(
        await screen.findByRole("region", { name: "Your charges" }),
      ).toBeDefined();
      expect(screen.queryByText(/\bplan\b|allowance|renew/i)).toBeNull();
      expect(askedOfPlan).not.toHaveBeenCalled();
    },
  );

  it("opens a team to its people", async () => {
    openSpend({ viewer: NICHOLAS, view: "org" });
    const card = within(
      await screen.findByRole("region", { name: "Where the credits went" }),
    );
    await userEvent
      .setup()
      .click(await card.findByRole("button", { name: /^S?Sales/ }));

    const panel = within(await screen.findByRole("dialog"));
    expect(panel.getByText("Lee Chen")).toBeDefined();
  });

  it("keeps a team's side for its billing manager in a month it used nothing", async () => {
    openSpend({
      viewer: SAM,
      view: "teams",
      handlers: [
        http.get("*/api/orgs/:orgId/spend", ({ request }) => {
          const ever = spendOf("teams", SAM);
          return HttpResponse.json(
            new URL(request.url).searchParams.has("from")
              ? { ...ever, total_spent: 0, transaction_count: 0, teams: [] }
              : ever,
          );
        }),
      ],
    });

    expect(await screen.findByRole("tab", { name: "Sales" })).toBeDefined();
    expect(
      await screen.findByText(/^You manage billing for Sales, so you see/),
    ).toBeDefined();
  });

  it("shows a team's admin that team first", async () => {
    openSpend({
      viewer: SAM,
      view: "teams",
      teams: [teamOf("team-sales", "Sales", { is_team_admin: true })],
    });

    expect(await screen.findByRole("tab", { name: "Sales" })).toBeDefined();
    expect(
      screen.getByText("Where Sales's credits went, and your own use."),
    ).toBeDefined();
    expect(
      await screen.findByText(/^You're a team admin of Sales, so you see/),
    ).toBeDefined();
  });

  it("speaks of the teams of somebody who manages two", async () => {
    openSpend({
      viewer: SAM,
      view: "teams",
      teams: [
        teamOf("team-sales", "Sales", { is_team_admin: true }),
        teamOf("team-growth", "Growth", { is_team_admin: true }),
      ],
    });
    expect(
      await screen.findByText(
        "Where your teams' credits went, and your own use.",
      ),
    ).toBeDefined();
  });

  it("doesn't say who pays for work, used or not", async () => {
    openSpend({ viewer: SAM, view: "own" });
    expect(await screen.findByText("$5.00 this month.")).toBeDefined();
    expect(screen.queryByText(/\bpays\b/)).toBeNull();
    closeOrgBilling();

    openSpend({
      viewer: SAM,
      view: "own",
      handlers: [
        http.get("*/api/orgs/:orgId/spend", () =>
          HttpResponse.json({ ...spendOf("own", SAM), teams: [] }),
        ),
      ],
    });
    expect(
      await screen.findByText(
        "When a workflow you start runs, what it used shows here, by team.",
      ),
    ).toBeDefined();
  });

  it("gives a member one page, of their own use", async () => {
    openSpend({ viewer: SAM, view: "own" });

    expect(
      await screen.findByText("What your work in Acme used."),
    ).toBeDefined();
    expect(
      await screen.findByRole("region", { name: "What your work used" }),
    ).toBeDefined();
    expect(screen.queryByRole("tab")).toBeNull();
    expect(screen.queryByText("Where the credits went")).toBeNull();
  });

  it("offers a retry when the spend can't be read", async () => {
    let isDown = true;
    openSpend({
      viewer: SAM,
      view: "own",
      handlers: [
        http.get("*/api/orgs/:orgId/spend", () =>
          isDown
            ? HttpResponse.json({ detail: "down" }, { status: 503 })
            : HttpResponse.json(spendOf("own", SAM)),
        ),
      ],
    });
    const retry = await screen.findByRole("button", { name: "Try Again" });
    expect(screen.getByText("Couldn't load what was spent.")).toBeDefined();
    const title = screen.getByRole("heading", { name: "Spend" });
    expect(title.parentElement?.children).toHaveLength(1);

    isDown = false;
    await userEvent.setup().click(retry);
    expect(
      await screen.findByText("What your work in Acme used."),
    ).toBeDefined();
  });

  it("waits for another organization's spend, and doesn't call it a failure", async () => {
    const arrival = Promise.withResolvers<void>();
    onTestFinished(() => arrival.resolve());
    const askedForOther = vi.fn();
    openSpend({
      viewer: SAM,
      view: "own",
      handlers: [
        http.get("*/api/orgs/:orgId/spend", async ({ params }) => {
          if (params.orgId === "org-other") {
            askedForOther();
            await arrival.promise;
          }
          return HttpResponse.json(spendOf("own", SAM));
        }),
      ],
    });
    await screen.findByText("What your work in Acme used.");

    act(() =>
      useOrgTeamStore.setState(({ orgs }) => ({
        orgs: [...orgs, { ...ACME, id: "org-other", name: "Other" }],
        activeOrgID: "org-other",
      })),
    );
    await waitFor(() => expect(askedForOther).toHaveBeenCalled());
    expect(screen.queryByText(/^Couldn't load/)).toBeNull();
    expect(screen.queryByText(/^What your work in/)).toBeNull();

    arrival.resolve();
    expect(
      await screen.findByText("What your work in Other used."),
    ).toBeDefined();
  });

  it("goes to Billing where payments are on", async () => {
    openSpend({
      viewer: NICHOLAS,
      view: "org",
      handlers: [getGetPlatformConfigMockHandler({ payment_enabled: true })],
    });

    await waitFor(() =>
      expect(navigation.replace).toHaveBeenCalledWith("/settings/billing"),
    );
    expect(screen.queryByText("Spend")).toBeNull();
  });

  it("isn't there for a person's own organization", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    openSpend({ viewer: SAM, view: "own" });
    await screen.findByText("What your work in Acme used.");
    expect(navigation.notFound).not.toHaveBeenCalled();

    expect(() =>
      useOrgTeamStore.setState({ activeOrgID: PERSONAL.id }),
    ).not.toThrow();
    await waitFor(() => expect(navigation.notFound).toHaveBeenCalled());
  });
});
