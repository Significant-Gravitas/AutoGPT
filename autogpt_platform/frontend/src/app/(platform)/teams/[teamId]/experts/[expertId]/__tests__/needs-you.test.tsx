import type { PauseOfTeamExpert } from "@/app/api/__generated__/models/pauseOfTeamExpert";
import type { TeamExpertBudgets } from "@/app/api/__generated__/models/teamExpertBudgets";
import type { TeamExpertLimitsUsed } from "@/app/api/__generated__/models/teamExpertLimitsUsed";
import type { TeamExpertPermissions } from "@/app/api/__generated__/models/teamExpertPermissions";
import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import * as analytics from "@/services/experts/experts-analytics";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";
import TeamExpertPage from "../page";
import {
  EXPERT_URL,
  MANAGER,
  MEMBER,
  routine,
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

const BY_BUDGET: PauseOfTeamExpert = {
  why: "weekly_budget",
  used: 2000,
  weekly_budget: 2000,
};
const BY_NADIA: PauseOfTeamExpert = {
  why: "by_hand",
  paused_by_user_id: "nadia",
  paused_by_name: "Nadia",
  from_outside_the_team: true,
};
const BUDGETS: TeamExpertBudgets = {
  weekly: 2000,
  daily: null,
  five_hour: null,
  approval_threshold: 1000,
  approval_window: "week",
};

function usedThisWeek(weekly: number, daily = 0): TeamExpertLimitsUsed {
  const from_zero_at = new Date(Date.now() + 86_400_000);
  return {
    weekly: { used: weekly, from_zero_at },
    daily: { used: daily, from_zero_at },
    five_hour: { used: 0, from_zero_at },
  };
}

let calls: string[];

function servePaused(
  pause: PauseOfTeamExpert | null,
  permissions: TeamExpertPermissions = MANAGER,
) {
  serveExpert(permissions, {
    paused_at: new Date("2026-12-28T00:00:00Z"),
    pause,
  });
}

function serveWaiting(
  permissions: TeamExpertPermissions = MANAGER,
  budgets: Partial<TeamExpertBudgets> = {},
) {
  serveExpert(
    permissions,
    { budgets: { ...BUDGETS, ...budgets } },
    { limits_used: usedThisWeek(1250, 1100), waits_for_spend_approval: true },
  );
}

function serveRoutines(routines: TeamExpertRoutine[]) {
  server.use(
    http.get(`${EXPERT_URL}/routines`, () => {
      calls.push("routines");
      return HttpResponse.json({ routines, permissions: MANAGER });
    }),
  );
}

function renderPage() {
  render(
    <NuqsTestingAdapter hasMemory>
      <TeamExpertPage />
      <Toaster />
    </NuqsTestingAdapter>,
  );
}

beforeEach(() => {
  openCompany();
  work.offReason = null;
  calls = [];
  serveTeam();
  serveRoutines([]);
  server.use(
    http.get("*/api/home", () => {
      calls.push("home");
      return HttpResponse.json({ attention: [] });
    }),
    http.get(`${EXPERT_URL}/runs`, () =>
      HttpResponse.json({ runs: [], has_more: false, next_before: null }),
    ),
    http.post(`${EXPERT_URL}/resume`, () => {
      calls.push("resume");
      serveExpert();
      return HttpResponse.json({});
    }),
    http.post(`${EXPERT_URL}/spending/approve`, () => {
      calls.push("approve");
      serveExpert();
      return HttpResponse.json({});
    }),
  );
});

afterEach(leaveCompany);

const findCards = () => screen.findByRole("region", { name: "Needs you" });
const queryCards = () => screen.queryByRole("region", { name: "Needs you" });

describe("What a team's expert needs, on its page", () => {
  it("resumes at once after its weekly budget paused it", async () => {
    servePaused(BY_BUDGET);
    renderPage();
    const cards = await findCards();
    expect(within(cards).getByText("Waiting")).toBeDefined();
    expect(
      within(cards).getByText("Weekly budget reached: $20.00 of $20.00."),
    ).toBeDefined();
    expect(
      within(cards).getByText(
        "Resume lets Maria work again for everyone in Design, and the limits count from zero.",
      ),
    ).toBeDefined();
    // The card's is the only one.
    const tracked = vi.spyOn(analytics, "trackFunnel");
    await userEvent.click(screen.getByRole("button", { name: /^Resume/ }));
    expect(await screen.findByText("Resumed")).toBeDefined();
    expect(tracked).toHaveBeenCalledWith("home_attention_actioned", {
      kind: "paused",
      action: "resume",
      surface: "expert_page",
    });
    await waitFor(() => expect(queryCards()).toBeNull());
    // The expert was read again too.
    expect(await screen.findByRole("button", { name: "Pause" })).toBeDefined();
    expect(calls.filter((call) => call === "resume")).toHaveLength(1);
    expect(calls).not.toContain("home");
  });

  it.each([
    [BY_NADIA, "Nadia paused it, from outside the team."],
    [
      { ...BY_NADIA, paused_by_name: null, from_outside_the_team: false },
      "Someone paused it.",
    ],
  ])("asks first after a person's pause (%#)", async (pause, sentence) => {
    servePaused(pause);
    renderPage();
    const cards = await findCards();
    expect(within(cards).getByText(sentence)).toBeDefined();
    expect(within(cards).queryByText("Waiting")).toBeNull();
    expect(within(cards).queryByText(/^Resume lets/)).toBeNull();
    await userEvent.click(
      within(cards).getByRole("button", { name: /^Resume/ }),
    );
    const dialog = await screen.findByRole("dialog", { name: "Resume Maria?" });
    expect(dialog.textContent).toContain(`${sentence} Once resumed,`);
    expect(calls).not.toContain("resume");
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Resume" }),
    );
    expect(await screen.findByText("Resumed")).toBeDefined();
    expect(calls).toContain("resume");
  });

  it("still asks while it isn't known who paused it", async () => {
    servePaused(null);
    renderPage();
    await userEvent.click(
      within(await findCards()).getByRole("button", { name: /^Resume/ }),
    );
    const dialog = await screen.findByRole("dialog", { name: "Resume Maria?" });
    expect(within(dialog).getByText(/^Once resumed,/)).toBeDefined();
    expect(calls).not.toContain("resume");
  });

  it.each([
    [
      "week" as const,
      "$12.50",
      "Maria has used $12.50 this week. Approving lets Maria go past $10.00 for everyone in Design until the week ends. The limits still hold: $20.00 a week.",
    ],
    [
      "day" as const,
      "$11.00",
      /^Maria has used \$11\.00 today\. Approving lets Maria go past \$10\.00 for everyone in Design until tomorrow at \d+:\d\d [AP]M\. The limits still hold: \$20\.00 a week\.$/,
    ],
  ])(
    "asks before it approves more, counted by the %s",
    async (approval_window, used, question) => {
      serveWaiting(MANAGER, { approval_window });
      renderPage();
      const cards = await findCards();
      expect(
        within(cards).getByText("Maria needs approval to spend more"),
      ).toBeDefined();
      expect(
        within(cards).getByText(
          `It has used ${used}, and works on past $10.00 only with approval.`,
        ),
      ).toBeDefined();
      await userEvent.click(
        within(cards).getByRole("button", { name: /^Approve more/ }),
      );
      const dialog = await screen.findByRole("dialog", {
        name: "Let Maria spend more?",
      });
      expect(await within(dialog).findByText(question)).toBeDefined();
      expect(calls).not.toContain("approve");
      await userEvent.click(
        within(dialog).getByRole("button", { name: "Approve more" }),
      );
      expect(await screen.findByText("Approved")).toBeDefined();
      await waitFor(() => expect(queryCards()).toBeNull());
      expect(calls).toContain("approve");
    },
  );

  it("approves nothing on Not now", async () => {
    serveWaiting();
    renderPage();
    await userEvent.click(
      within(await findCards()).getByRole("button", { name: /^Approve more/ }),
    );
    const dialog = await screen.findByRole("dialog", {
      name: "Let Maria spend more?",
    });
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Not now" }),
    );
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(calls).not.toContain("approve");
  });

  it("takes a routine over from its card, which then goes", async () => {
    let orphan = routine("Links", {
      responsible_user_id: null,
      stopped_by: "nobody_responsible",
      version: "v7",
    });
    const enabled: unknown[] = [];
    serveExpert(MANAGER, { needs_someone_responsible: true });
    server.use(
      http.get(`${EXPERT_URL}/routines`, () =>
        HttpResponse.json({
          routines: [orphan, routine("Mentions")],
          permissions: MANAGER,
        }),
      ),
      http.post(
        `${EXPERT_URL}/routines/:id/enable`,
        async ({ request, params }) => {
          enabled.push([params.id, await request.json()]);
          orphan = routine("Links");
          serveExpert();
          return HttpResponse.json({
            routine: orphan,
            notice: "It runs on your usage.",
          });
        },
      ),
    );
    renderPage();
    await userEvent.click(
      await within(await findCards()).findByRole("button", {
        name: "Take it over: “Links” needs someone responsible",
      }),
    );
    expect(enabled).toEqual([]);
    const dialog = await screen.findByRole("dialog", {
      name: "Take over “Links”?",
    });
    const take = within(dialog).getByRole("button", { name: "Take it over" });
    await waitFor(() => expect(take.hasAttribute("disabled")).toBe(false));
    await userEvent.click(take);
    expect(await screen.findByText("It's yours now")).toBeDefined();
    expect(enabled).toEqual([["Links", { version: "v7" }]]);
    await waitFor(() => expect(queryCards()).toBeNull());
  });

  it("resumes nobody who is being fired", async () => {
    let answer = () => {};
    const isHeld = new Promise<void>((resolve) => {
      answer = resolve;
    });
    onTestFinished(() => answer());
    servePaused(BY_BUDGET);
    server.use(
      http.delete(EXPERT_URL, async () => {
        await isHeld;
        return new HttpResponse(null, { status: 204 });
      }),
    );
    renderPage();
    const resume = within(await findCards()).getByRole("button", {
      name: /^Resume/,
    });
    expect(resume.hasAttribute("disabled")).toBe(false);
    await userEvent.click(screen.getByRole("button", { name: "Fire Maria" }));
    const confirm = await screen.findByTestId("fire-expert-confirm");
    await waitFor(() => expect(confirm.hasAttribute("disabled")).toBe(false));
    await userEvent.click(confirm);
    await waitFor(() => expect(resume.hasAttribute("disabled")).toBe(true));
  });

  it("names each routine nobody is responsible for, after the pause", async () => {
    serveExpert(MANAGER, {
      paused_at: new Date("2026-12-28T00:00:00Z"),
      pause: BY_BUDGET,
      needs_someone_responsible: true,
    });
    serveRoutines([
      routine("Links", { stopped_by: "nobody_responsible" }),
      routine("Mentions"),
      routine("Numbers", { stopped_by: "not_a_manager" }),
    ]);
    renderPage();
    const cards = await findCards();
    await within(cards).findByText("“Links” needs someone responsible");
    expect(
      within(cards)
        .getAllByRole("button")
        .map((button) => button.getAttribute("aria-label")),
    ).toEqual([
      "Resume: Maria is paused",
      "Take it over: “Links” needs someone responsible",
      "Take it over: “Numbers” needs someone responsible",
    ]);
    expect(
      within(cards).getByText(
        "Maria has stopped doing it: whoever was responsible has no account any more.",
      ),
    ).toBeDefined();
    expect(
      within(cards).getByText(
        "Maria has stopped doing it: whoever was responsible no longer manages the team's experts.",
      ),
    ).toBeDefined();
  });

  it("says that a routine needs somebody also when it can't be loaded which", async () => {
    let isDown = true;
    serveExpert(MANAGER, { needs_someone_responsible: true });
    server.use(
      http.get(`${EXPERT_URL}/routines`, () =>
        isDown
          ? HttpResponse.json({ detail: "Down" }, { status: 500 })
          : HttpResponse.json({
              routines: [
                routine("Rankings watch", {
                  responsible_user_id: null,
                  stopped_by: "nobody_responsible",
                }),
              ],
              permissions: MANAGER,
            }),
      ),
    );
    renderPage();
    const cards = await findCards();
    expect(
      within(cards).getByText("A routine needs someone responsible"),
    ).toBeDefined();
    expect(
      within(cards).getByText("Couldn't load Maria's routines."),
    ).toBeDefined();
    const again = () =>
      within(cards).getByRole("button", { name: "Try again" });
    await userEvent.click(again());
    await waitFor(() => expect(again().hasAttribute("disabled")).toBe(false));

    isDown = false;
    await userEvent.click(again());
    expect(
      await screen.findByText("“Rankings watch” needs someone responsible"),
    ).toBeDefined();
    expect(
      screen.queryByText("A routine needs someone responsible"),
    ).toBeNull();
  });

  it("leaves a routine that needs somebody to its row, for a member", async () => {
    serveExpert(MEMBER, { needs_someone_responsible: true });
    serveRoutines([
      routine("Rankings watch", {
        responsible_user_id: null,
        stopped_by: "nobody_responsible",
      }),
    ]);
    renderPage();
    expect(await screen.findByText("1 isn't running")).toBeDefined();
    expect(queryCards()).toBeNull();
    expect(screen.queryByText(/needs someone responsible/i)).toBeNull();
  });

  it("shows nothing when nothing is needed", async () => {
    serveExpert();
    renderPage();
    await screen.findByRole("button", { name: "Pause" });
    expect(queryCards()).toBeNull();
  });

  it("tells a member who can resume it", async () => {
    servePaused(BY_BUDGET, MEMBER);
    renderPage();
    expect(
      await screen.findByText(
        "Maria is paused. Nadia Rahman can resume Maria.",
      ),
    ).toBeDefined();
    expect(queryCards()).toBeNull();
    expect(screen.queryByRole("button", { name: /^Resume/ })).toBeNull();
  });

  it("tells a member who can approve more, without the amounts", async () => {
    serveWaiting(MEMBER);
    renderPage();
    expect(
      await screen.findByText(
        "Maria needs approval to spend more. Nadia Rahman can approve more.",
      ),
    ).toBeDefined();
    expect(queryCards()).toBeNull();
  });

  it.each([
    ["Resume", /^Resume/, () => servePaused(BY_BUDGET)],
    ["Approve more", /^Approve more/, () => serveWaiting()],
  ])(
    "switches %s off once the plan has ended, and says why",
    async (_what, name, serve) => {
      work.offReason = "Read-only until Acme's plan is renewed";
      serve();
      renderPage();
      const button = within(await findCards()).getByRole("button", { name });
      expect(button.hasAttribute("disabled")).toBe(true);
      await userEvent.hover(button.parentElement!);
      expect((await screen.findByRole("tooltip")).textContent).toContain(
        "Read-only until Acme's plan is renewed",
      );
    },
  );
});
