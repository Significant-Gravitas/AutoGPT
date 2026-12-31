import {
  getHireExpertMockHandler,
  getListExpertsMockHandler,
  getListExpertTemplatesMockHandler,
} from "@/app/api/__generated__/endpoints/experts/experts.msw";
import {
  getGetV2GetOrganizationPlanStatusMockHandler,
  getGetV2ListWorkspaceMembersMockHandler,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetPlatformConfigMockHandler } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import type { Expert } from "@/app/api/__generated__/models/expert";
import { setLastUsedTeam } from "@/components/contextual/TeamPicker/helpers";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { JUST_YOU, useHireTargetStore } from "@/services/experts/hire-target";
import { useOrgTeamStore } from "@/services/org-team/store";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";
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
import { ExpertsSection } from "../components/ExpertsSection/ExpertsSection";
import { ExpertPage } from "../experts/[expertId]/components/ExpertPage";
import MarketplaceLayout from "../layout";

const EXPERTS_URL = "*/api/orgs/org-acme/workspaces/:teamID/experts";

const { push, trackFunnel } = vi.hoisted(() => ({
  push: vi.fn(),
  trackFunnel: vi.fn(),
}));
vi.mock("@/services/experts/experts-analytics", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/services/experts/experts-analytics")
  >()),
  trackFunnel,
}));
vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useRouter: () => ({ push, prefetch: vi.fn(), replace: vi.fn() }),
  usePathname: () => "/marketplace",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({ expertId: "template-remy" }),
}));
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-lee" },
    isLoggedIn: true,
    isUserLoading: false,
  }),
}));

function template(name: string): Expert {
  return {
    id: `template-${name.toLowerCase()}`,
    name,
    avatar_url: null,
    role: "Marketing",
    job_title: "Email Marketing Manager",
    tagline: null,
    bio: null,
    skills: [],
    identity: "",
    voice_preferences: "",
    boundaries: "",
    protected_soul_rules: [],
    is_template: true,
    source_template_id: null,
    is_archived: false,
    workflows: [],
    weekly_budget: 1000,
  };
}

const REMY = template("Remy");
const NOOR = template("Noor");

// Whom each team has hired, and whether the person may hire for it.
let hired: Record<string, string[]>;
let mayHire: Record<string, boolean>;
let asked: string[];
let refuse: Record<string, object | undefined>;

function serveTeams(...names: string[]) {
  useOrgTeamStore.setState({
    listedTeamIDs: [],
    teams: ["General", ...names].map((name) => ({
      id: name,
      name,
      slug: null,
      isDefault: name === "General",
      joinPolicy: name === "Finance" ? "PRIVATE" : "OPEN",
      orgId: "org-acme",
      memberCount: 4,
    })),
  });
}

function renderList(queryClient?: QueryClient) {
  return render(
    <>
      <ExpertsSection />
      <Toaster />
    </>,
    { queryClient },
  );
}

/** Time only passes when the test says so, however slow the machine is. */
function stopClock() {
  const pause = globalThis.setTimeout;
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
  onTestFinished(() => void vi.useRealTimers());
  const step = (milliseconds: number) =>
    act(() => vi.advanceTimersByTimeAsync(milliseconds));
  return {
    step,
    /** Lets requests be answered, and React Query pass that on, which takes it
     *  a timer of no length: a millisecond each round. */
    settle: async (isSettled: () => boolean) => {
      do {
        await act(() => new Promise<void>((resolve) => pause(resolve, 1)));
        await step(1);
      } while (!isSettled());
    },
  };
}

function renderPage() {
  render(
    <>
      <ExpertPage />
      <Toaster />
    </>,
  );
}

function openList(name = "Remy") {
  return userEvent.click(
    screen.getByRole("button", { name: `Choose who to hire ${name} for` }),
  );
}

function getStartedHires() {
  return trackFunnel.mock.calls.filter(([event]) => event === "hire_started");
}

function getRows() {
  return screen.getAllByRole("option").map((row) => row.textContent);
}

function tick(name: string) {
  return userEvent.click(
    screen.getByRole("option", { name: new RegExp(`^.?${name}`) }),
  );
}

const COMPUTER = window.innerWidth;

function setScreenWidth(width: number) {
  window.innerWidth = width;
  window.dispatchEvent(new Event("resize"));
}

beforeEach(() => {
  window.localStorage.clear();
  push.mockClear();
  trackFunnel.mockClear();
  openCompany();
  serveTeams("Design", "Finance", "Platform");
  setLastUsedTeam("org-acme", "Platform");
  hired = {};
  mayHire = { Design: true, Finance: true, Platform: true };
  asked = [];
  refuse = {};
  server.use(
    getGetPlatformConfigMockHandler({ payment_enabled: false }),
    getListExpertTemplatesMockHandler([REMY, NOOR]),
    getListExpertsMockHandler([]),
    getGetV2ListWorkspaceMembersMockHandler([
      {
        id: "nadia",
        user_id: "nadia",
        email: "nadia@example.com",
        name: "Nadia Rahman",
        is_admin: true,
        is_billing_manager: false,
        joined_at: new Date("2026-12-01T00:00:00Z"),
      },
    ]),
    http.get(EXPERTS_URL, ({ params }) => {
      const team = String(params.teamID);
      return HttpResponse.json({
        experts: (hired[team] ?? []).map((id) => ({
          id: `${team}-${id}`,
          source_template_id: id,
        })),
        permissions: {
          access: "team_admin",
          can_manage: mayHire[team] ?? false,
          can_stop: true,
          can_chat: false,
        },
      });
    }),
    http.post(`${EXPERTS_URL}/hire`, async ({ params, request }) => {
      const team = String(params.teamID);
      const { template_id } = (await request.json()) as { template_id: string };
      asked.push(team);
      const refusal = refuse[team];
      if (refusal) return HttpResponse.json(refusal, { status: 409 });
      hired[team] = [...(hired[team] ?? []), template_id];
      return HttpResponse.json({
        expert: { id: "new", name: "Remy", setup_status: "ready" },
        permissions: {},
      });
    }),
  );
});

afterEach(() => {
  useHireTargetStore.getState().forget();
  leaveCompany();
  setScreenWidth(COMPUTER);
  window.history.replaceState({}, "", "/");
});

describe("Hiring for teams, from a card in the Marketplace", () => {
  it("hires for the team the person works in, with one press", async () => {
    // Design comes first and has experts, but isn't the one hired for.
    hired = { Design: ["template-noor"] };
    renderList();
    const [button] = await screen.findAllByRole("button", {
      name: "Hire for Platform",
    });
    // An impatient person presses twice.
    fireEvent.click(button);
    fireEvent.click(button);

    expect(await screen.findByText("Remy joined Platform")).toBeDefined();
    expect(await screen.findByText("Platform's")).toBeDefined();
    expect(
      screen.getByRole("link", { name: "See experts" }).getAttribute("href"),
    ).toBe("/experts?team=Platform");
    // Only the other expert can still be hired for it.
    expect(
      screen.getAllByRole("button", { name: "Hire for Platform" }),
    ).toHaveLength(1);
    expect(asked).toEqual(["Platform"]);
    expect(getStartedHires()).toEqual([
      [
        "hire_started",
        {
          template_id: "template-remy",
          surface: "expert_page",
          team_count: 1,
          for_self: false,
        },
      ],
    ]);
    // A team's hire doesn't lead into a chat, which isn't ready.
    expect(push).not.toHaveBeenCalled();
  });

  it("lists who it can be for, and why not", async () => {
    hired = { Finance: ["template-remy"] };
    mayHire = { Platform: true, Finance: true };
    renderList();
    await screen.findAllByRole("button", { name: "Hire for Platform" });
    await openList();

    await screen.findByText("Nadia Rahman manages Design's experts.");
    expect(screen.getByRole("listbox", { name: "Your teams" })).toBeDefined();
    // General isn't in it, and who can't be picked comes last.
    expect(getRows()).toEqual([
      expect.stringMatching(/Just you$/),
      "PPlatform4 members",
      "DDesignNadia Rahman manages Design's experts.",
      "FFinanceRemy is already Finance's.",
    ]);
    expect(
      screen
        .getAllByRole("option")
        .map((row) => row.getAttribute("aria-disabled")),
    ).toEqual(["false", "false", "true", "true"]);

    await userEvent.type(screen.getByRole("combobox"), "xyz");
    expect(screen.getByText("No team of yours matches “xyz”.")).toBeDefined();
  });

  it("closes the message once its button leads to the expert", async () => {
    renderList();
    const [button] = await screen.findAllByRole("button", {
      name: "Hire for Platform",
    });
    await userEvent.click(button);
    await userEvent.click(
      await screen.findByRole("link", { name: "See experts" }),
    );
    await waitFor(() =>
      expect(screen.queryByText("Remy joined Platform")).toBeNull(),
    );
  });

  it("takes the message away once another organization is open", async () => {
    renderList();
    const [button] = await screen.findAllByRole("button", {
      name: "Hire for Platform",
    });
    await userEvent.click(button);
    await screen.findByRole("link", { name: "See experts" });
    act(() => useOrgTeamStore.setState({ activeOrgID: "org-other" }));
    await waitFor(() =>
      expect(screen.queryByText("Remy joined Platform")).toBeNull(),
    );
  });

  it("leads nowhere when another organization was opened while it hired", async () => {
    const answer = Promise.withResolvers<void>();
    server.use(
      http.post(`${EXPERTS_URL}/hire`, async () => {
        await answer.promise;
        return undefined;
      }),
    );
    renderList();
    const [button] = await screen.findAllByRole("button", {
      name: "Hire for Platform",
    });
    await userEvent.click(button);
    act(() => useOrgTeamStore.setState({ activeOrgID: "org-other" }));
    answer.resolve();
    expect(await screen.findByText("Remy joined Platform")).toBeDefined();
    expect(screen.queryByRole("link", { name: "See experts" })).toBeNull();
  });

  it("keeps the message until its button can be reached", async () => {
    renderList();
    const [button] = await screen.findAllByRole("button", {
      name: "Hire for Platform",
    });
    const clock = stopClock();
    fireEvent.click(button);
    await clock.settle(
      () => screen.queryByText("Remy joined Platform") !== null,
    );
    await clock.step(9_000);
    expect(screen.getByRole("link", { name: "See experts" })).toBeDefined();
    await clock.step(2_000);
    await clock.step(1_000);
    expect(screen.queryByText("Remy joined Platform")).toBeNull();
  });

  it("asks once for each team, and again only for the one that failed", async () => {
    refuse = { Design: { detail: "Down" } };
    renderList();
    await screen.findAllByRole("button", { name: "Hire for Platform" });
    await openList();
    await tick("Design");
    const panel = screen.getByRole("dialog");
    expect(
      within(panel).getByText(
        "Platform and Design each get their own Remy, with their own connections and weekly limit.",
      ),
    ).toBeDefined();
    await userEvent.click(
      within(panel).getByRole("button", { name: "Hire for 2 teams" }),
    );

    expect(
      await screen.findByText(
        "Remy joined Platform. Hiring for Design didn't work.",
      ),
    ).toBeDefined();
    expect([...asked].sort()).toEqual(["Design", "Platform"]);
    // The whole hire didn't work: there is only the way to finish it.
    expect(screen.queryByRole("link", { name: "See experts" })).toBeNull();
    // The panel stays, with only Design ticked.
    expect(
      await within(panel).findByRole("button", { name: "Hire for Design" }),
    ).toBeDefined();
    expect(getRows()).toContain("PPlatformRemy is already Platform's.");

    refuse = {};
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    // The first message goes, and its answer follows.
    await waitFor(() =>
      expect(screen.queryByText(/Hiring for Design didn't work/)).toBeNull(),
    );
    expect(await screen.findByText("Remy joined Design")).toBeDefined();
    expect(asked.slice(2)).toEqual(["Design"]);
  });

  it("says that a team is full", async () => {
    refuse = {
      Platform: { detail: { code: "active_expert_limit", limit: 35 } },
    };
    renderList();
    const [button] = await screen.findAllByRole("button", {
      name: "Hire for Platform",
    });
    await userEvent.click(button);
    expect(
      await screen.findByText("Platform can't add another expert yet"),
    ).toBeDefined();
    expect(
      screen.getByText(
        "A team can have 35 experts at work. Fire one of Platform's on the Experts page first.",
      ),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Try again" })).toBeNull();
  });

  it("hires for the person and a team together", async () => {
    const own = vi.fn();
    server.use(
      getHireExpertMockHandler(async ({ request }) => {
        own(await request.json());
        return {} as never;
      }),
    );
    renderList();
    await screen.findAllByRole("button", { name: "Hire for Platform" });
    await openList();
    await tick("Just you");
    const panel = screen.getByRole("dialog");
    await userEvent.click(
      within(panel).getByRole("button", { name: "Hire for you and Platform" }),
    );
    expect(
      await screen.findByText("You and Platform each have your own Remy now."),
    ).toBeDefined();
    // The server starts the person's own expert: they stay here, and don't open
    // its chat.
    expect(own.mock.calls).toEqual([
      [{ template_id: "template-remy", surface: "expert_page", kickoff: true }],
    ]);
    // One press, however many it is for.
    expect(getStartedHires()).toEqual([
      [
        "hire_started",
        expect.objectContaining({ team_count: 1, for_self: true }),
      ],
    ]);
    expect(push).not.toHaveBeenCalled();
    expect(asked).toEqual(["Platform"]);
  });

  it("offers no second try to somebody who has as many experts as they can", async () => {
    server.use(
      http.post("*/api/experts", () =>
        HttpResponse.json(
          { detail: { code: "active_expert_limit", limit: 20 } },
          { status: 409 },
        ),
      ),
    );
    renderList();
    await screen.findAllByRole("button", { name: "Hire for Platform" });
    await openList();
    await tick("Just you");
    await userEvent.click(
      within(screen.getByRole("dialog")).getByRole("button", {
        name: "Hire for you and Platform",
      }),
    );
    expect(
      await screen.findByText(
        "Remy joined Platform. Hiring for you didn't work.",
      ),
    ).toBeDefined();
    expect(
      screen.getByText(
        "You have as many experts as you can have. Fire one on the Experts page first.",
      ),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Try again" })).toBeNull();
  });

  it("hires for whoever is known once one team is slow to answer", async () => {
    const clock = stopClock();
    let answer = () => {};
    server.use(
      http.get("*/api/orgs/org-acme/workspaces/Platform/experts", async () => {
        await new Promise<void>((resolve) => {
          answer = resolve;
        });
        return HttpResponse.json({
          experts: [],
          permissions: { can_manage: true, can_chat: false },
        });
      }),
    );
    onTestFinished(() => answer());
    const queryClient = new QueryClient();
    renderList(queryClient);
    // Everything else has answered.
    await clock.settle(() => queryClient.isFetching() === 1);
    const [plain] = screen.getAllByRole("button", { name: "Hire" });
    await clock.step(1_000);
    expect(plain.hasAttribute("disabled")).toBe(true);
    await clock.step(1_000);
    vi.useRealTimers();

    // The team the person works in stays the choice, and waits.
    const [waiting] = await screen.findAllByRole("button", {
      name: "Hire for Platform",
    });
    expect(waiting.hasAttribute("disabled")).toBe(true);

    await openList();
    await tick("Design");
    const panel = screen.getByRole("dialog");
    expect(
      within(panel).getByRole("button", {
        name: "Hire for 2 teams",
      }),
    ).toHaveProperty("disabled", true);
    await userEvent.click(
      within(panel).getByRole("button", { name: "Remove Platform" }),
    );
    await userEvent.click(
      within(panel).getByRole("button", { name: "Hire for Design" }),
    );
    expect(await screen.findByText("Remy joined Design")).toBeDefined();
    expect(asked).toEqual(["Design"]);
  });

  it("keeps the team the person works in while its first request is tried again", async () => {
    let tries = 0;
    let answer = () => {};
    server.use(
      http.get("*/api/orgs/org-acme/workspaces/Platform/experts", async () => {
        tries += 1;
        if (tries === 1) {
          return HttpResponse.json({ detail: "Down" }, { status: 500 });
        }
        await new Promise<void>((resolve) => {
          answer = resolve;
        });
        return HttpResponse.json({
          experts: [],
          permissions: { can_manage: true, can_chat: false },
        });
      }),
    );
    onTestFinished(() => answer());
    renderList(
      new QueryClient({
        defaultOptions: { queries: { retry: 3, retryDelay: 1 } },
      }),
    );
    const [waiting] = await screen.findAllByRole("button", {
      name: "Hire for Platform",
    });
    await waitFor(() => expect(tries).toBe(2));
    expect(waiting.hasAttribute("disabled")).toBe(true);
    expect(screen.queryByRole("button", { name: "Hire" })).toBeNull();

    answer();
    await waitFor(() => expect(waiting.hasAttribute("disabled")).toBe(false));
  });

  describe("with a team that couldn't be asked", () => {
    let isDown: boolean;
    const own = vi.fn();

    beforeEach(() => {
      isDown = true;
      own.mockClear();
      useHireTargetStore
        .getState()
        .choose({ orgID: "org-acme", ids: [JUST_YOU, "Platform"] });
      server.use(
        http.get("*/api/orgs/org-acme/workspaces/Platform/experts", () =>
          isDown
            ? HttpResponse.json({ detail: "Down" }, { status: 500 })
            : HttpResponse.json({
                experts: [],
                permissions: { can_manage: true, can_chat: false },
              }),
        ),
        http.post("*/api/experts", () => {
          own();
          return HttpResponse.json({});
        }),
      );
    });

    async function findRefused() {
      renderList();
      const [button] = await screen.findAllByRole("button", {
        name: "Hire for you and Platform",
      });
      await openList();
      const panel = screen.getByRole("dialog");
      expect((await within(panel).findByRole("status")).textContent).toBe(
        "We couldn't check whether you can hire for Platform. Try again, or take it off.",
      );
      return { button, panel };
    }

    it("names it and hires nobody, not the person alone either", async () => {
      const { button, panel } = await findRefused();
      const inPanel = within(panel).getByRole("button", {
        name: "Hire for you and Platform",
      });
      for (const hire of [button, inPanel]) {
        expect(hire.hasAttribute("disabled")).toBe(true);
        await userEvent.click(hire);
      }
      expect(
        getRows().filter((row) => row?.includes("Couldn't check this team.")),
      ).toHaveLength(1);
      expect(own).not.toHaveBeenCalled();
      expect(asked).toEqual([]);
    });

    it("hires for both once it answers", async () => {
      const { panel } = await findRefused();
      isDown = false;
      await userEvent.click(
        within(panel).getByRole("button", { name: "Try again" }),
      );
      const hire = within(panel).getByRole("button", {
        name: "Hire for you and Platform",
      });
      await waitFor(() => expect(hire.hasAttribute("disabled")).toBe(false));
      await userEvent.click(hire);
      expect(
        await screen.findByText(
          "You and Platform each have your own Remy now.",
        ),
      ).toBeDefined();
      expect(own).toHaveBeenCalledOnce();
      expect(asked).toEqual(["Platform"]);
    });

    it.each([
      ["the person", "Just you", "Hire for Platform"],
      ["another team", "Design", "Hire for you and 2 teams"],
    ])("stays when %s is ticked or not", async (_, name, label) => {
      const { panel } = await findRefused();
      await tick(name);
      const hire = await within(panel).findByRole("button", { name: label });
      expect(hire.hasAttribute("disabled")).toBe(true);
      expect(within(panel).getByRole("status")).toBeDefined();
      expect(
        within(panel).getByRole("button", { name: "Remove Platform" }),
      ).toBeDefined();
    });

    it.each([
      [
        "its chip",
        () =>
          userEvent.click(
            screen.getByRole("button", { name: "Remove Platform" }),
          ),
      ],
      ["its row", () => tick("Platform")],
      [
        "its row with the keyboard",
        async () => {
          await userEvent.type(screen.getByRole("combobox"), "platf");
          await userEvent.keyboard("{Enter}");
        },
      ],
    ])("goes only when it is taken off by %s", async (_, takeOff) => {
      const { panel } = await findRefused();
      await takeOff();
      const hire = await within(panel).findByRole("button", { name: "Hire" });
      expect(hire.hasAttribute("disabled")).toBe(false);
      expect(within(panel).queryByRole("status")).toBeNull();
      // Off, it can't be ticked again.
      await tick("Platform");
      expect(
        within(panel).queryByRole("button", { name: "Remove Platform" }),
      ).toBeNull();
    });
  });

  it("leaves out a team whose experts were closed meanwhile", async () => {
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    render(<ExpertsSection />, { queryClient });
    await screen.findAllByRole("button", { name: "Hire for Platform" });
    server.use(
      http.get("*/api/orgs/org-acme/workspaces/Platform/experts", () =>
        HttpResponse.json({ detail: "Closed" }, { status: 403 }),
      ),
    );
    await act(() => queryClient.invalidateQueries());
    expect(await screen.findAllByRole("button", { name: "Hire" })).toHaveLength(
      2,
    );
    await openList();
    expect(getRows().join()).not.toContain("Platform");
  });

  it("starts anew once the person may hire for none of the chosen teams", async () => {
    mayHire = { Design: true, Platform: true };
    useHireTargetStore
      .getState()
      .choose({ orgID: "org-acme", ids: ["Finance"] });
    renderList();
    const buttons = await screen.findAllByRole("button", {
      name: "Hire for Platform",
    });
    await waitFor(() =>
      expect(buttons.map((button) => button.hasAttribute("disabled"))).toEqual([
        false,
        false,
      ]),
    );
  });

  it("hires for the person alone once the team chosen with them is out of reach", async () => {
    mayHire = { Design: true, Platform: true };
    const own = vi.fn();
    server.use(
      getHireExpertMockHandler(() => {
        own();
        return { expert: { ...REMY, id: "hired-remy" } } as never;
      }),
    );
    useHireTargetStore
      .getState()
      .choose({ orgID: "org-acme", ids: [JUST_YOU, "Finance"] });
    renderList();
    // Another button stands there until the teams have answered.
    const button = await waitFor(() => {
      const [first] = screen.getAllByRole("button", { name: "Hire" });
      expect(first.hasAttribute("disabled")).toBe(false);
      return first;
    });
    await userEvent.click(button);
    // The hire is over once it has led to the expert's chat.
    await waitFor(() => expect(push).toHaveBeenCalledOnce());
    expect(own).toHaveBeenCalledOnce();
    expect(asked).toEqual([]);
    expect(getStartedHires()).toEqual([
      [
        "hire_started",
        { template_id: "template-remy", surface: "expert_page" },
      ],
    ]);
  });

  it("goes on with the chosen teams they may still hire for", async () => {
    mayHire = { Design: true, Platform: true };
    useHireTargetStore
      .getState()
      .choose({ orgID: "org-acme", ids: ["Finance", "Design"] });
    renderList();
    expect(
      await screen.findAllByRole("button", { name: "Hire for Design" }),
    ).toHaveLength(2);
  });

  it("hires for nobody once everybody is taken off", async () => {
    renderList();
    await screen.findAllByRole("button", { name: "Hire for Platform" });
    await openList();
    await tick("Platform");
    await userEvent.keyboard("{Escape}");
    expect(
      screen
        .getAllByRole("button", { name: "Hire" })
        .map((button) => button.hasAttribute("disabled")),
    ).toEqual([true, true]);
  });

  it("keeps the ticks for the other experts", async () => {
    renderList();
    await screen.findAllByRole("button", { name: "Hire for Platform" });
    await openList("Remy");
    await tick("Platform");
    await tick("Design");
    await userEvent.keyboard("{Escape}");
    expect(
      screen.getAllByRole("button", { name: "Hire for Design" }),
    ).toHaveLength(2);
  });

  it("starts with the team the Experts page showed, and forgets it later", async () => {
    useHireTargetStore
      .getState()
      .choose({ orgID: "org-acme", ids: ["Finance"] });
    const { rerender, unmount } = render(
      <MarketplaceLayout>
        <ExpertsSection />
      </MarketplaceLayout>,
    );
    expect(
      await screen.findAllByRole("button", { name: "Hire for Finance" }),
    ).toHaveLength(2);

    // Any other page of the Marketplace is no leaving.
    window.history.replaceState({}, "", "/marketplace/skills");
    rerender(<MarketplaceLayout>Skills</MarketplaceLayout>);
    expect(useHireTargetStore.getState().chosen).not.toBeNull();

    window.history.replaceState({}, "", "/home");
    unmount();
    expect(useHireTargetStore.getState().chosen).toBeNull();
  });

  it("hires nobody once the plan has ended", async () => {
    server.use(
      getGetPlatformConfigMockHandler({ payment_enabled: true }),
      getGetV2GetOrganizationPlanStatusMockHandler({
        state: "ended",
        ends_at: new Date("2026-12-21T00:00:00Z"),
        full_access_until: new Date("2026-12-21T00:00:00Z"),
        org_id: "org-acme",
        org_name: "Acme",
        owner_name: "Dana",
        can_renew: false,
      }),
    );
    renderList();
    await waitFor(() =>
      expect(
        screen
          .getAllByRole("button", { name: "Hire for Platform" })
          .map((button) => button.hasAttribute("disabled")),
      ).toEqual([true, true]),
    );
  });

  it.each([
    ["are closed for the account", 403, 1, true],
    ["can't be read", 500, 4, false],
  ])(
    "asks whom to hire for only where teams' experts %s",
    async (_, status, tries, isYou) => {
      const answers = vi.fn();
      server.use(
        http.get(EXPERTS_URL, ({ params }) => {
          answers(params.teamID);
          return HttpResponse.json({ detail: "No" }, { status });
        }),
      );
      // As in the app, whose requests are tried again when they fail.
      const queryClient = new QueryClient({
        defaultOptions: { queries: { retry: 3, retryDelay: 20 } },
      });
      render(<ExpertsSection />, { queryClient });

      // The team they work in may be wanted: nobody is hired in its place.
      const name = isYou ? "Hire" : "Hire for Platform";
      await waitFor(() => {
        expect(answers).toHaveBeenCalledTimes(3 * tries);
        expect(queryClient.isFetching()).toBe(0);
        expect(
          screen
            .getAllByRole("button", { name })
            .map((button) => button.hasAttribute("disabled")),
        ).toEqual([!isYou, !isYou]);
      });
      expect(
        screen.queryAllByRole("button", { name: /^Choose who/ }),
      ).toHaveLength(isYou ? 0 : 2);
    },
  );

  it("tries again in the company it began in", async () => {
    const places: (string | null)[] = [];
    let isRefused = true;
    server.use(
      http.post("*/api/experts", ({ request }) => {
        places.push(request.headers.get("X-Org-Id"));
        return isRefused
          ? HttpResponse.json({ detail: "No" }, { status: 500 })
          : HttpResponse.json({});
      }),
    );
    renderList();
    await screen.findAllByRole("button", { name: "Hire for Platform" });
    await openList();
    await tick("Just you");
    await userEvent.click(
      within(screen.getByRole("dialog")).getByRole("button", {
        name: "Hire for you and Platform",
      }),
    );
    const again = await screen.findByRole("button", { name: "Try again" });

    isRefused = false;
    act(() => useOrgTeamStore.setState({ activeOrgID: "org-other" }));
    await userEvent.click(again);
    await waitFor(() => expect(places).toEqual(["org-acme", "org-acme"]));
  });

  it("offers no choice to somebody who may hire for no team", async () => {
    mayHire = {};
    renderList();
    await waitFor(() =>
      expect(
        screen
          .getAllByRole("button", { name: "Hire" })
          .map((button) => button.hasAttribute("disabled")),
      ).toEqual([false, false]),
    );
    expect(screen.queryByRole("button", { name: /^Choose who/ })).toBeNull();
  });
});

describe("Hiring for teams, on an expert's own page", () => {
  it("names the expert to somebody who may hire for no team", async () => {
    mayHire = {};
    renderPage();
    const hire = await screen.findByRole("button", { name: "Hire Remy" });
    expect(hire.hasAttribute("disabled")).toBe(false);
    expect(screen.queryByRole("combobox")).toBeNull();
  });

  it("shows the field, what the hire means, and the button", async () => {
    renderPage();
    const field = await screen.findByRole("combobox", { name: "Hire for" });
    expect(
      screen.getByText(
        "Hiring Remy costs nothing extra. Remy's work draws on Acme's balance, capped at $10 a week for each team. A team that had Remy before keeps its old limit. The limit can be changed after hiring.",
      ),
    ).toBeDefined();
    expect(
      screen.getByText(
        "All 4 members of Platform will see Remy. Chat with a team's expert is not ready yet. Remy uses Platform's connections.",
      ),
    ).toBeDefined();

    await userEvent.click(field);
    await tick("Design");
    await tick("Finance");
    expect(
      screen.getByText(
        "Each team gets its own Remy, with its own connections and weekly limit.",
      ),
    ).toBeDefined();
    // The list is open: the press on the button has to land.
    await userEvent.click(
      screen.getByRole("button", { name: "Hire for 3 teams" }),
    );
    expect(
      await screen.findByText("Remy joined Platform, Design and Finance"),
    ).toBeDefined();
    // To the first of them.
    expect(
      screen.getByRole("link", { name: "See experts" }).getAttribute("href"),
    ).toBe("/experts?team=Platform");
    expect(await screen.findByText("3 teams'")).toBeDefined();
    // Nobody is ticked any more, and who has the expert can't be again.
    expect(screen.queryByRole("button", { name: /^Hire for/ })).toBeNull();
    expect(screen.queryByRole("button", { name: /^Remove/ })).toBeNull();
    expect(asked).toHaveLength(3);
  });

  it("opens a drawer on a phone, and takes a chip off without it", async () => {
    setScreenWidth(390);
    renderPage();
    const field = await screen.findByRole("button", { name: "Hire for" });
    await userEvent.click(
      screen.getByRole("button", { name: "Remove Platform" }),
    );
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(
      screen.getByRole("button", { name: "Hire" }).hasAttribute("disabled"),
    ).toBe(true);

    field.focus();
    await userEvent.keyboard("{Enter}");
    const drawer = await screen.findByRole("dialog", { name: "Hire for" });
    fireEvent.click(within(drawer).getByRole("option", { name: /^.?Design/ }));
    fireEvent.click(
      within(drawer).getByRole("button", { name: "Hire for Design" }),
    );
    expect(await screen.findByText("Remy joined Design")).toBeDefined();
    await waitFor(() =>
      expect(drawer.getAttribute("data-state")).toBe("closed"),
    );
  });
});
