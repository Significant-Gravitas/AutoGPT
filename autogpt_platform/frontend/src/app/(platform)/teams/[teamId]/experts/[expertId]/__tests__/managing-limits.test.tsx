import type { TeamExpertBudgets } from "@/app/api/__generated__/models/teamExpertBudgets";
import type { TeamExpertLimitsUsed } from "@/app/api/__generated__/models/teamExpertLimitsUsed";
import type { TeamExpertPermissions } from "@/app/api/__generated__/models/teamExpertPermissions";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import TeamExpertPage from "../page";
import {
  EXPERT_URL,
  MANAGER,
  MEMBER,
  serveExpert,
  serveTeam,
} from "./fixtures";

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useRouter: () => ({ push: vi.fn(), prefetch: vi.fn(), replace: vi.fn() }),
  usePathname: () => "/teams/design/experts/maria",
  useParams: () => ({ teamId: "design", expertId: "maria" }),
  useSearchParams: () => new URLSearchParams(),
}));
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-lee" },
    isLoggedIn: true,
    isUserLoading: false,
  }),
}));

const work = vi.hoisted(() => ({ offReason: null as string | null }));
vi.mock("@/services/org-team/useOrgWork", () => ({
  useOrgWork: () => work,
}));

let budgets: TeamExpertBudgets;
let used: TeamExpertLimitsUsed | null;
let changes: unknown[];
let resets: unknown[];

function counted(weekly: number, daily: number, fiveHour = 0) {
  const from_zero_at = new Date(Date.now() + 86_400_000);
  return {
    weekly: { used: weekly, from_zero_at },
    daily: { used: daily, from_zero_at },
    five_hour: { used: fiveHour, from_zero_at },
  };
}

function openLimits(permissions: TeamExpertPermissions = MANAGER) {
  serveExpert(permissions, () => ({ budgets }), {
    get limits_used() {
      return used;
    },
  });
  render(
    <NuqsTestingAdapter hasMemory searchParams="?tab=limits">
      <TeamExpertPage />
      <Toaster />
    </NuqsTestingAdapter>,
  );
  return screen.findByRole("region", { name: "Limits" });
}

const findCard = () => screen.findByRole("region", { name: "Maria budget" });

beforeEach(() => {
  openCompany();
  work.offReason = null;
  budgets = {
    weekly: 2000,
    daily: 500,
    five_hour: null,
    approval_threshold: 1000,
    approval_window: "week",
  };
  used = counted(640, 120);
  changes = [];
  resets = [];
  serveTeam();
  server.use(
    http.get(`${EXPERT_URL}/routines`, () =>
      HttpResponse.json({ routines: [], permissions: MANAGER }),
    ),
    http.patch(`${EXPERT_URL}/budget`, async ({ request }) => {
      changes.push(await request.json());
      return HttpResponse.json({});
    }),
    http.post(`${EXPERT_URL}/budget/reset`, async ({ request }) => {
      const body = (await request.json()) as { window: string };
      resets.push(body);
      if (body.window === "week") used = counted(0, 120);
      if (body.window === "day") used = counted(640, 0);
      return HttpResponse.json({});
    }),
  );
});

afterEach(leaveCompany);

describe("changing a team's expert's limits", () => {
  it.each([
    [
      "the tab",
      "Change limits",
      () => screen.findByRole("region", { name: "Limits" }),
    ],
    ["the card on the cover", "Edit budget", findCard],
  ])("opens the four of them from %s", async (_where, name, find) => {
    await openLimits();
    await userEvent.click(within(await find()).getByRole("button", { name }));

    const dialog = await screen.findByRole("dialog", { name: "Budget limits" });
    const valueOf = (label: string) =>
      within(dialog).getByLabelText<HTMLInputElement>(label).value;
    expect(valueOf("Weekly budget")).toBe("20");
    expect(valueOf("Daily limit (optional)")).toBe("5");
    expect(valueOf("5-hour limit (optional)")).toBe("");
    expect(valueOf("Approval needed past (optional)")).toBe("10");
    expect(
      within(dialog).getByText("All 5 members of Design share this limit."),
    ).toBeDefined();
    expect(
      within(dialog).getByText(
        "Past this much in a week, Maria's paid work waits until someone who manages Design's experts approves more. Leave empty for the default, or enter 0 to never ask.",
      ),
    ).toBeDefined();
  });

  async function openDialog() {
    await userEvent.click(
      within(await openLimits()).getByRole("button", { name: "Change limits" }),
    );
    const dialog = await screen.findByRole("dialog", { name: "Budget limits" });
    const field = within(dialog).getByLabelText<HTMLInputElement>(
      "Approval needed past (optional)",
    );
    const save = () =>
      userEvent.click(
        within(dialog).getByRole("button", { name: "Save budget" }),
      );
    return { dialog, field, save };
  }

  it.each([
    ["an amount", "7.50", 750],
    ["nothing, for the default", "", null],
    ["0, to never ask", "0", 0],
  ])(
    "saves %s for the approval, and nothing else",
    async (_what, typed, sent) => {
      const { field, save } = await openDialog();
      await userEvent.clear(field);
      if (typed) await userEvent.type(field, typed);
      await save();

      await waitFor(() =>
        expect(changes).toEqual([{ approval_threshold: sent }]),
      );
      expect(await screen.findByText("Budget updated")).toBeDefined();
    },
  );

  it("leaves the approval alone when another limit is changed", async () => {
    const { dialog, save } = await openDialog();
    const weekly = within(dialog).getByLabelText("Weekly budget");
    await userEvent.clear(weekly);
    await userEvent.type(weekly, "30");
    await save();

    await waitFor(() => expect(changes).toEqual([{ weekly_budget: 3000 }]));
  });

  it("says 0 for one that never asks, and counts by the day where the server does", async () => {
    budgets = { ...budgets, approval_threshold: null, approval_window: "day" };
    const { dialog, field } = await openDialog();
    expect(field.value).toBe("0");
    expect(
      within(dialog).getByText(/^Past this much in a day, Maria's paid work/),
    ).toBeDefined();
  });

  it("refuses what isn't an amount", async () => {
    const { dialog, field } = await openDialog();
    await userEvent.clear(field);
    await userEvent.type(field, "ten");

    expect(
      within(dialog).getByText("Enter a dollar amount like 25 or 12.50"),
    ).toBeDefined();
    expect(
      within(dialog)
        .getByRole("button", { name: "Save budget" })
        .hasAttribute("disabled"),
    ).toBe(true);
  });

  it("keeps the typing as it is", async () => {
    const { field } = await openDialog();
    await expectTypingKept(field, "7", 1);
  });
});

describe("counting a limit from zero again", () => {
  it.each([
    ["week", "weekly budget", "Weekly budget", "$0.00 of $20.00"],
    ["day", "daily limit", "Daily limit", "$0.00 of $5.00"],
  ])("resets the %s at once", async (window, name, said, value) => {
    const limits = await openLimits();
    await userEvent.click(
      within(limits).getByRole("button", { name: `Reset ${name}` }),
    );

    expect(
      await screen.findByText(`${said} counts from zero again`),
    ).toBeDefined();
    expect(resets).toEqual([{ window }]);
    expect(await within(limits).findByText(value)).toBeDefined();
  });

  it("does it from the cover too", async () => {
    await openLimits();
    await userEvent.click(
      within(await findCard()).getByRole("button", {
        name: "Reset weekly spend",
      }),
    );
    expect(
      await screen.findByText("Weekly budget counts from zero again"),
    ).toBeDefined();
    expect(resets).toEqual([{ window: "week" }]);
  });

  const resetNames = (limits: HTMLElement) =>
    within(limits)
      .queryAllByRole("button", { name: /^Reset/ })
      .map((button) => button.getAttribute("aria-label"));

  it("offers it only for a limit that counts something", async () => {
    budgets = { ...budgets, five_hour: 300 };
    used = counted(0, 0, 20);
    // The week's stays: a pause it caused can outlast its count.
    expect(resetNames(await openLimits())).toEqual([
      "Reset weekly budget",
      "Reset 5-hour limit",
    ]);
  });

  it("offers it for every limit that is set while what is used isn't known", async () => {
    used = null;
    expect(resetNames(await openLimits())).toEqual([
      "Reset weekly budget",
      "Reset daily limit",
    ]);
  });

  it("offers none without a weekly budget", async () => {
    budgets = { ...budgets, weekly: null, daily: null };
    expect(resetNames(await openLimits())).toEqual([]);
    expect(
      within(await findCard()).queryByRole("button", { name: /^Reset/ }),
    ).toBeNull();
  });

  it("says what the server says when it can't", async () => {
    server.use(
      http.post(`${EXPERT_URL}/budget/reset`, () =>
        HttpResponse.json(
          {
            detail: "Could not reach the expert's spend counter. Try again.",
          },
          { status: 503 },
        ),
      ),
    );
    const limits = await openLimits();
    await userEvent.click(
      within(limits).getByRole("button", { name: "Reset weekly budget" }),
    );
    expect(
      await screen.findByText(
        "Could not reach the expert's spend counter. Try again.",
      ),
    ).toBeDefined();
    expect(screen.queryByText(/counts from zero again/)).toBeNull();
  });

  it("is off once the plan has stopped, while the limits can still be changed", async () => {
    work.offReason = "Read-only until Acme's plan is renewed";
    const limits = await openLimits();
    const isOff = (within_: HTMLElement, name: string) =>
      within(within_).getByRole("button", { name }).hasAttribute("disabled");

    expect(isOff(limits, "Reset weekly budget")).toBe(true);
    expect(isOff(await findCard(), "Reset weekly spend")).toBe(true);
    expect(isOff(limits, "Change limits")).toBe(false);
    expect(isOff(await findCard(), "Edit budget")).toBe(false);
  });
});

it("gives a member nothing to press", async () => {
  const limits = await openLimits(MEMBER);
  expect(within(limits).getByText("$6.40 of $20.00")).toBeDefined();
  expect(within(limits).queryAllByRole("button")).toEqual([]);
  expect(within(await findCard()).queryAllByRole("button")).toEqual([]);
});
