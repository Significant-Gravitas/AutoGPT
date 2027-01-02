import { getGetTeamExpertQueryKey } from "@/app/api/__generated__/endpoints/experts/experts";
import {
  getListExpertSetupItemsMockHandler,
  getListExpertsMockHandler,
} from "@/app/api/__generated__/endpoints/experts/experts.msw";
import {
  getGetV2ListOrganizationMembersMockHandler,
  getGetV2ListWorkspaceMembersMockHandler,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetPlatformConfigMockHandler } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import { getGetV1ListExecutionSchedulesForAUserMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertPermissions } from "@/app/api/__generated__/models/teamExpertPermissions";
import type { TeamMemberResponse } from "@/app/api/__generated__/models/teamMemberResponse";
import {
  getLastUsedTeam,
  setLastUsedTeam,
} from "@/components/contextual/TeamPicker/helpers";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { forgetKeptSouls } from "@/services/experts/kept-souls";
import { useHireTargetStore } from "@/services/experts/hire-target";
import { type Team, useOrgTeamStore } from "@/services/org-team/store";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import {
  act,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import {
  NuqsTestingAdapter,
  type OnUrlUpdateFunction,
} from "nuqs/adapters/testing";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";
import {
  servePlan,
  STOPPED,
} from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import ExpertsPage from "../page";

const EXPERTS_URL = "*/api/orgs/org-acme/workspaces/:teamID/experts";

function team(id: string, name: string, over: Partial<Team> = {}): Team {
  return {
    id,
    name,
    slug: id,
    isDefault: false,
    joinPolicy: "OPEN",
    orgId: "org-acme",
    memberCount: 4,
    ...over,
  };
}

const TEAMS = [
  team("general", "General", { isDefault: true, memberCount: 12 }),
  team("design", "Design"),
  team("sales", "Sales", { joinPolicy: "PRIVATE" }),
];

function teamExpert(name: string, over: Partial<TeamExpert> = {}): TeamExpert {
  return {
    id: `expert-${name.toLowerCase()}`,
    organization_id: "org-acme",
    team_id: "design",
    created_at: new Date("2026-12-20T00:00:00Z"),
    created_by_user_id: "user-nadia",
    source_template_id: `template-${name.toLowerCase()}`,
    name,
    avatar_url: null,
    color: "",
    role: "Marketing",
    job_title: "SEO Content Manager",
    tagline: null,
    bio: null,
    categories: [],
    identity: "",
    voice_preferences: "",
    boundaries: "",
    workflows: [],
    budgets: null,
    connected_providers: [],
    soul_version: "as-read",
    paused_at: null,
    setup_status: "ready",
    setup_failures: [],
    ...over,
  };
}

const MANAGER: TeamExpertPermissions = {
  access: "team_admin",
  can_manage: true,
  can_stop: true,
  can_chat: false,
};
const MEMBER: TeamExpertPermissions = {
  access: "team_member",
  can_manage: false,
  can_stop: false,
  can_chat: false,
};

let experts: Record<string, TeamExpert[]>;
let permissions: TeamExpertPermissions;

function serveMembers(members: [name: string, isAdmin: boolean][]) {
  server.use(
    getGetV2ListWorkspaceMembersMockHandler(
      members.map(
        ([name, isAdmin]): TeamMemberResponse => ({
          id: name,
          user_id: name,
          email: `${name}@example.com`,
          name,
          is_admin: isAdmin,
          is_billing_manager: false,
          joined_at: new Date("2026-12-01T00:00:00Z"),
        }),
      ),
    ),
  );
}

function setScreenWidth(width: number) {
  window.innerWidth = width;
  window.dispatchEvent(new Event("resize"));
}

const COMPUTER = window.innerWidth;

interface PageOptions {
  queryClient?: QueryClient;
  onUrlUpdate?: OnUrlUpdateFunction;
}

function renderPage(
  search = "",
  { queryClient, onUrlUpdate }: PageOptions = {},
) {
  render(
    <NuqsTestingAdapter
      searchParams={search}
      hasMemory
      // Else what the page changes as it opens is lost.
      resetUrlUpdateQueueOnMount={!onUrlUpdate}
      onUrlUpdate={onUrlUpdate}
    >
      <ExpertsPage />
      <Toaster />
    </NuqsTestingAdapter>,
    { queryClient },
  );
}

async function pickTeam(from: string, to: string) {
  await userEvent.click(
    within(await findSection(from)).getByRole("button", {
      name: `${from}. Show another team's experts`,
    }),
  );
  await userEvent.click(
    await screen.findByRole("radio", { name: new RegExp(`^${to}\\b`) }),
  );
}

function findSection(name: string) {
  return screen.findByRole("region", { name: `${name} experts` });
}

beforeEach(() => {
  window.localStorage.clear();
  openCompany();
  useOrgTeamStore.setState({ teams: TEAMS, listedTeamIDs: ["sales"] });
  setLastUsedTeam("org-acme", "design");
  experts = { design: [teamExpert("Maria")] };
  permissions = MANAGER;
  serveMembers([["Nadia Rahman", true]]);
  server.use(
    getListExpertsMockHandler([]),
    getListExpertSetupItemsMockHandler([]),
    getGetV1ListExecutionSchedulesForAUserMockHandler([]),
    getGetPlatformConfigMockHandler({ payment_enabled: false }),
    getGetV2ListOrganizationMembersMockHandler([]),
    http.get(`${EXPERTS_URL}/:expertID`, ({ params }) =>
      HttpResponse.json({
        expert: experts[String(params.teamID)]?.find(
          ({ id }) => id === params.expertID,
        ),
        permissions,
      }),
    ),
    http.get(EXPERTS_URL, ({ params }) =>
      HttpResponse.json({
        experts: experts[String(params.teamID)] ?? [],
        permissions,
      }),
    ),
  );
});

afterEach(() => {
  forgetKeptSouls();
  useHireTargetStore.getState().forget();
  leaveCompany();
  setScreenWidth(COMPUTER);
});

describe("One team's experts on the Experts page", () => {
  it.each([
    ["while the server keeps it closed", false],
    // There is no way to a chat on this page yet.
    ["also once the server allows it", true],
  ])("says that chat isn't ready, %s", async (_, can_chat) => {
    permissions = { ...MANAGER, can_chat };
    renderPage();

    const section = await findSection("Design");
    expect(
      within(section).getByText("Everyone in Design sees these."),
    ).toBeDefined();
    const card = within(section).getByRole("article", { name: "Maria" });
    expect(
      within(card).getByText("Chat with a team's expert is not ready yet."),
    ).toBeDefined();
    expect(within(card).queryByRole("button", { name: "Chat" })).toBeNull();
    expect(
      within(card)
        .getByRole("link", { name: "View Maria" })
        .getAttribute("href"),
    ).toBe("/teams/design/experts/expert-maria");
  });

  it.each([
    ["never picked", null],
    ["left", "gone"],
  ])(
    "starts on General when a team was %s, and none has experts",
    async (_, teamID) => {
      setLastUsedTeam("org-acme", teamID);
      experts = {};
      renderPage();

      const section = await findSection("General");
      expect(
        await within(section).findByText("General has no experts yet"),
      ).toBeDefined();
      expect(
        within(section).getByText(
          "An expert for everyone at Acme is not possible yet.",
        ),
      ).toBeDefined();
      expect(within(section).queryByText(/sees these/)).toBeNull();
      expect(within(section).getByRole("heading").textContent).toBe(
        "GGeneralexperts",
      );
    },
  );

  describe("when it would open on General", () => {
    const maria = teamExpert("Maria");
    const sasha = teamExpert("Sasha", { team_id: "sales" });

    beforeEach(() => setLastUsedTeam("org-acme", "general"));

    it.each([
      [
        "the first in the sidebar's order",
        { sales: [sasha], design: [maria] },
        "Sales",
      ],
      ["one after a team without any", { design: [maria] }, "Design"],
    ])("opens on a team that has experts: %s", async (_, given, name) => {
      experts = given;
      renderPage();
      expect(await findSection(name)).toBeDefined();
      expect(useHireTargetStore.getState().chosen).toBeNull();
    });

    it("waits for the first team rather than show another, or General", async () => {
      experts = { design: [maria], sales: [sasha] };
      let answer = () => {};
      const isHeld = new Promise<void>((resolve) => {
        answer = resolve;
      });
      onTestFinished(() => answer());
      let designAnswered = false;
      // Every section and box that was ever there, however briefly.
      const seen = new Set<string>();
      const observer = new MutationObserver(() => {
        for (const section of screen.queryAllByRole("region")) {
          seen.add(section.getAttribute("aria-label") ?? "");
        }
        if (screen.queryByText("General has no experts yet")) seen.add("box");
      });
      observer.observe(document.body, { childList: true, subtree: true });
      onTestFinished(() => observer.disconnect());
      server.use(
        http.get(EXPERTS_URL, async ({ params }) => {
          if (params.teamID === "sales") await isHeld;
          else designAnswered = true;
          return HttpResponse.json({
            experts: experts[String(params.teamID)] ?? [],
            permissions,
          });
        }),
      );
      renderPage();
      await waitFor(() => expect(designAnswered).toBe(true));
      expect(screen.queryByRole("region", { name: / experts$/ })).toBeNull();

      answer();
      expect(await findSection("Sales")).toBeDefined();
      expect([...seen]).not.toContain("General experts");
      expect([...seen]).not.toContain("Design experts");
      expect([...seen]).not.toContain("box");
    });

    it("isn't held up by a team that can't be asked", async () => {
      server.use(
        http.get("*/api/orgs/org-acme/workspaces/sales/experts", () =>
          HttpResponse.json({ detail: "Down" }, { status: 500 }),
        ),
      );
      // As in the app, it is asked again, and not at once.
      renderPage("", {
        queryClient: new QueryClient({
          defaultOptions: { queries: { retry: 1, retryDelay: 60_000 } },
        }),
      });
      expect(await findSection("Design")).toBeDefined();
    });

    it("drops a link to a team that isn't the open organization's", async () => {
      const onUrlUpdate = vi.fn();
      renderPage("?team=elsewhere", { onUrlUpdate });
      expect(await findSection("Design")).toBeDefined();
      await waitFor(() =>
        expect(onUrlUpdate).toHaveBeenCalledWith(
          expect.objectContaining({ queryString: "" }),
        ),
      );
    });

    it("keeps the link until the teams are loaded", async () => {
      const onUrlUpdate = vi.fn();
      const teams = useOrgTeamStore.getState().teams;
      useOrgTeamStore.setState({
        isLoaded: false,
        teams: teams.filter(({ id }) => id !== "design"),
      });
      renderPage("?team=design", { onUrlUpdate });
      await screen.findByRole("heading", { level: 1 });

      act(() => useOrgTeamStore.setState({ isLoaded: true, teams }));
      expect(await findSection("Design")).toBeDefined();
      expect(onUrlUpdate).not.toHaveBeenCalled();
    });

    it("shows General's own box to whoever picks it", async () => {
      renderPage();
      await pickTeam("Design", "General");
      expect(
        await within(await findSection("General")).findByText(
          "General has no experts yet",
        ),
      ).toBeDefined();
    });

    it("ticks the team for a hire only once it was picked", async () => {
      experts = { design: [maria], sales: [sasha] };
      renderPage();
      await findSection("Sales");
      await userEvent.click(screen.getByRole("link", { name: "Hire expert" }));
      expect(useHireTargetStore.getState().chosen).toBeNull();
      // Nor does creating one start with a team, or the app move to it.
      await userEvent.click(
        screen.getAllByRole("link", { name: "Create an expert" })[0],
      );
      expect(useHireTargetStore.getState().chosen).toBeNull();
      expect(getLastUsedTeam("org-acme")).toBe("general");

      await pickTeam("Sales", "Design");
      await findSection("Design");
      await userEvent.click(screen.getByRole("link", { name: "Hire expert" }));
      expect(useHireTargetStore.getState().chosen).toEqual({
        orgID: "org-acme",
        ids: ["design"],
      });
    });
  });

  it("stays on the team the person works in, though it has no experts", async () => {
    setLastUsedTeam("org-acme", "sales");
    renderPage();
    expect(
      await within(await findSection("Sales")).findByText(
        "Sales has no experts yet",
      ),
    ).toBeDefined();
  });

  it.each([
    ["General", "general"],
    ["another team", "sales"],
  ])(
    "opens on the team the message names, with the app on %s",
    async (_, lastUsed) => {
      setLastUsedTeam("org-acme", lastUsed);
      // Sales comes first and has experts too.
      experts.sales = [teamExpert("Sasha", { team_id: "sales" })];
      renderPage("?team=design");
      expect(
        await within(await findSection("Design")).findByRole("article", {
          name: "Maria",
        }),
      ).toBeDefined();
      await userEvent.click(screen.getByRole("link", { name: "Hire expert" }));
      expect(useHireTargetStore.getState().chosen?.ids).toEqual(["design"]);
      expect(getLastUsedTeam("org-acme")).toBe(lastUsed);

      await pickTeam("Design", "Sales");
      expect(await findSection("Sales")).toBeDefined();
    },
  );

  it("lists your teams with their experts, and shows the one you pick", async () => {
    experts.sales = ["Sasha", "Zara", "Max", "Vera"].map((name) =>
      teamExpert(name, { team_id: "sales" }),
    );
    renderPage();

    const section = await findSection("Design");
    await userEvent.click(
      within(section).getByRole("button", {
        name: "Design. Show another team's experts",
      }),
    );
    const list = await screen.findByRole("radiogroup", {
      name: "Show experts for",
    });
    await within(list).findByText(/2 others$/);
    // General, then as in the sidebar, then the rest.
    expect(
      within(list)
        .getAllByRole("radio")
        .map((row) => row.textContent),
    ).toEqual([
      "GGeneralEveryone at Acme · 12 members · No experts yet",
      "SSalesPrivate · 4 members · Sasha, Zara and 2 others",
      "DDesign4 members · Maria",
    ]);

    await userEvent.click(within(list).getAllByRole("radio")[1]);
    const sales = await findSection("Sales");
    expect(
      await within(sales).findByRole("article", { name: "Sasha" }),
    ).toBeDefined();
    expect(screen.queryByRole("article", { name: "Maria" })).toBeNull();
  });

  it("says who manages the experts, and offers nothing, to someone who doesn't", async () => {
    permissions = MEMBER;
    renderPage();

    const section = await findSection("Design");
    expect(
      await within(section).findByText(
        "Nadia Rahman manages Design's experts.",
      ),
    ).toBeDefined();
    expect(
      within(section).queryByRole("button", {
        name: /^(.* actions|Edit Soul)$/,
      }),
    ).toBeNull();
  });

  it("names several who manage them by their first names", async () => {
    permissions = MEMBER;
    serveMembers([
      ["Nadia Rahman", true],
      ["Lee Chen", true],
      ["Kim Park", true],
      ["Sam Ortiz", false],
    ]);
    renderPage();

    const section = await findSection("Design");
    expect(
      await within(section).findByText(
        "Nadia, Lee and Kim manage Design's experts.",
      ),
    ).toBeDefined();
  });

  it("invites whoever may to hire the first one, for that team", async () => {
    experts = {};
    renderPage();

    const section = await findSection("Design");
    expect(
      await within(section).findByText("Design has no experts yet"),
    ).toBeDefined();
    expect(
      within(section).getByText("Hire one and everyone in Design will see it."),
    ).toBeDefined();
    const hire = within(section).getByRole("link", { name: "Hire expert" });
    hire.addEventListener("click", (event) => event.preventDefault());
    await userEvent.click(hire);
    expect(useHireTargetStore.getState().chosen).toEqual({
      orgID: "org-acme",
      ids: ["design"],
    });
  });

  it.each([
    ["the person may not hire for", "design", MEMBER],
    ["nobody can be hired for", "general", MANAGER],
  ])(
    "leaves the Marketplace its own start from a team that %s",
    async (_, shown, may) => {
      permissions = may;
      setLastUsedTeam("org-acme", shown);
      renderPage();
      await screen.findByRole("region", { name: /experts$/ });
      await userEvent.click(
        screen.getAllByRole("link", { name: "Hire expert" })[0],
      );
      expect(useHireTargetStore.getState().chosen).toBeNull();
    },
  );

  it("pauses, then offers to resume", async () => {
    server.use(
      http.post(`${EXPERTS_URL}/:expertID/pause`, () => {
        experts.design = [
          teamExpert("Maria", { paused_at: new Date("2026-12-29T00:00:00Z") }),
        ];
        return HttpResponse.json({ expert: experts.design[0], permissions });
      }),
    );
    renderPage();

    const section = await findSection("Design");
    await userEvent.click(
      within(section).getByRole("button", { name: "Maria actions" }),
    );
    await userEvent.click(
      await screen.findByRole("menuitem", { name: "Pause" }),
    );
    expect(await within(section).findByText("Paused")).toBeDefined();

    await userEvent.click(
      within(section).getByRole("button", { name: "Maria actions" }),
    );
    await screen.findByRole("menuitem", { name: "Resume" });
    expect(
      screen.getAllByRole("menuitem").map((item) => item.textContent),
    ).toEqual(["Resume", "Edit budget", "Fire Maria"]);
  });

  it.each([
    ["its weekly budget", { why: "weekly_budget" as const }, null],
    [
      "a person",
      { why: "by_hand" as const, paused_by_name: "Nadia" },
      "Nadia paused it. Once resumed,",
    ],
  ])("resumes from the dots after a pause by %s", async (_, pause, asks) => {
    let resumed = 0;
    experts.design = [
      teamExpert("Maria", {
        paused_at: new Date("2026-12-29T00:00:00Z"),
        pause,
      }),
    ];
    server.use(
      http.post(`${EXPERTS_URL}/:expertID/resume`, () => {
        resumed += 1;
        experts.design = [teamExpert("Maria")];
        return HttpResponse.json({ expert: experts.design[0], permissions });
      }),
    );
    renderPage();
    const section = await findSection("Design");
    await userEvent.click(
      within(section).getByRole("button", { name: "Maria actions" }),
    );
    await userEvent.click(
      await screen.findByRole("menuitem", { name: "Resume" }),
    );
    if (asks) {
      const dialog = await screen.findByRole("dialog", {
        name: "Resume Maria?",
      });
      expect(dialog.textContent).toContain(asks);
      expect(resumed).toBe(0);
      await userEvent.click(
        within(dialog).getByRole("button", { name: "Resume" }),
      );
    }
    expect(await screen.findByText("Resumed")).toBeDefined();
    expect(resumed).toBe(1);
    await waitFor(() => {
      expect(screen.queryByRole("dialog")).toBeNull();
      expect(within(section).queryByText("Paused")).toBeNull();
    });
  });

  it("changes the limits the team shares", async () => {
    const saved: unknown[] = [];
    experts.design = [
      teamExpert("Maria", {
        budgets: {
          weekly: null,
          daily: 1000,
          five_hour: null,
          approval_threshold: 250,
        },
      }),
    ];
    server.use(
      http.patch(
        `${EXPERTS_URL}/:expertID/budget`,
        async ({ params, request }) => {
          saved.push([params.expertID, await request.json()]);
          return HttpResponse.json({ expert: experts.design[0], permissions });
        },
      ),
    );
    renderPage();

    const section = await findSection("Design");
    await userEvent.click(
      within(section).getByRole("button", { name: "Maria actions" }),
    );
    await userEvent.click(
      await screen.findByRole("menuitem", { name: "Edit budget" }),
    );
    const dialog = await screen.findByRole("dialog", { name: "Budget limits" });
    expect(
      within(dialog).getByText("All 4 members of Design share this limit."),
    ).toBeDefined();
    const weekly = within(dialog).getByLabelText("Weekly budget");
    // No limit, which is what an empty field doesn't mean.
    expect((weekly as HTMLInputElement).value).toBe("0");
    await userEvent.clear(weekly);
    await userEvent.type(weekly, "25");
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Save budget" }),
    );
    await waitFor(() =>
      expect(saved).toEqual([["expert-maria", { weekly_budget: 2500 }]]),
    );
  });

  it("edits the Soul from the card's pencil, and says nothing of a memory", async () => {
    const saved: unknown[] = [];
    experts.design = [teamExpert("Maria", { identity: "You find pages." })];
    server.use(
      http.patch(`${EXPERTS_URL}/:expertID/profile`, async ({ request }) => {
        saved.push(await request.json());
        return HttpResponse.json({ expert: experts.design[0], permissions });
      }),
    );
    renderPage();
    const section = await findSection("Design");
    await userEvent.click(
      within(section).getByRole("button", { name: "Edit Soul" }),
    );

    const voice = await screen.findByLabelText("Voice");
    expect(screen.queryByText(/learned/i)).toBeNull();
    await userEvent.type(voice, "Crisp.");
    await userEvent.click(screen.getByRole("button", { name: "Save Soul" }));
    await waitFor(() =>
      expect(saved).toEqual([
        {
          name: "Maria",
          identity: "You find pages.",
          voice_preferences: "Crisp.",
          boundaries: "",
        },
      ]),
    );
    expect(await screen.findByText("Soul saved")).toBeDefined();
  });

  it.each([
    ["pausing it", "Pause", null],
    ["changing its limits", "Edit budget", "Save budget"],
    ["firing it", "Fire Maria", "Fire Maria"],
  ])(
    "has the expert's own page read it anew after %s",
    async (_, item, confirm) => {
      experts.design = [
        teamExpert("Maria", {
          budgets: {
            weekly: 1000,
            daily: null,
            five_hour: null,
            approval_threshold: null,
          },
        }),
      ];
      const answer = () =>
        HttpResponse.json({ expert: experts.design[0], permissions });
      server.use(
        http.post(`${EXPERTS_URL}/:expertID/pause`, answer),
        http.patch(`${EXPERTS_URL}/:expertID/budget`, answer),
        http.delete(
          `${EXPERTS_URL}/:expertID`,
          () => new HttpResponse(null, { status: 204 }),
        ),
        http.get(`${EXPERTS_URL}/:expertID/routines`, () =>
          HttpResponse.json({ routines: [], permissions }),
        ),
      );
      // As left behind by a visit to its page. No failed request is sent again.
      const queryClient = new QueryClient({
        defaultOptions: { queries: { retry: false } },
      });
      const own = getGetTeamExpertQueryKey(
        "org-acme",
        "design",
        "expert-maria",
      );
      queryClient.setQueryData(own, { status: 200, data: {} });
      render(<ExpertsPage />, { queryClient });

      const section = await findSection("Design");
      await userEvent.click(
        within(section).getByRole("button", { name: "Maria actions" }),
      );
      await userEvent.click(
        await screen.findByRole("menuitem", { name: item }),
      );
      if (confirm) {
        const dialog = await screen.findByRole("dialog");
        if (item === "Edit budget") {
          await userEvent.type(
            within(dialog).getByLabelText("Weekly budget"),
            "0",
          );
        }
        await userEvent.click(
          within(dialog).getByRole("button", { name: confirm }),
        );
      }
      // Of a fired one nothing is kept that its page could still show.
      await waitFor(() => {
        const left = queryClient.getQueryState(own);
        if (item === "Fire Maria") expect(left).toBeUndefined();
        else expect(left?.isInvalidated).toBe(true);
      });
    },
  );

  it("lets someone who may only stop a paused expert do no more than fire it", async () => {
    permissions = { ...MEMBER, can_stop: true };
    experts.design = [
      teamExpert("Maria", { paused_at: new Date("2026-12-29T00:00:00Z") }),
    ];
    renderPage();

    const section = await findSection("Design");
    await userEvent.click(
      within(section).getByRole("button", { name: "Maria actions" }),
    );
    expect(
      (await screen.findAllByRole("menuitem")).map((item) => item.textContent),
    ).toEqual(["Fire Maria"]);
  });

  it("says what firing does to the team, and tells when it was refused", async () => {
    let isRefused = true;
    server.use(
      http.get(`${EXPERTS_URL}/:expertID/routines`, () =>
        HttpResponse.json({
          routines: [{ enabled: true }, { enabled: false }],
          permissions,
        }),
      ),
      http.delete(`${EXPERTS_URL}/:expertID`, () => {
        if (isRefused)
          return HttpResponse.json({ detail: "Not today." }, { status: 403 });
        experts.design = [];
        return new HttpResponse(null, { status: 204 });
      }),
    );
    renderPage();

    const section = await findSection("Design");
    await userEvent.click(
      within(section).getByRole("button", { name: "Maria actions" }),
    );
    await userEvent.click(
      await screen.findByRole("menuitem", { name: "Fire Maria" }),
    );
    const dialog = await screen.findByRole("dialog", { name: "Fire Maria?" });
    await within(dialog).findByText("Maria's routine stops.");
    expect(
      within(dialog)
        .getAllByRole("listitem")
        .map((line) => line.textContent),
    ).toEqual([
      "Maria stops working for all 4 members of Design.",
      "Installed workflows stay with Design.",
      "Maria's routine stops.",
      "Maria's work stays Design's.",
    ]);

    const confirm = within(dialog).getByTestId("fire-expert-confirm");
    await userEvent.click(confirm);
    expect(await screen.findByText("Could not fire Maria")).toBeDefined();
    expect(screen.getByText("Not today.")).toBeDefined();

    isRefused = false;
    await waitFor(() => expect(confirm.hasAttribute("disabled")).toBe(false));
    await userEvent.click(confirm);
    expect(await screen.findByText("Design has no experts yet")).toBeDefined();
  });

  it("says that it couldn't count the routines when firing, and tries again", async () => {
    let isDown = true;
    server.use(
      http.get(`${EXPERTS_URL}/:expertID/routines`, () =>
        isDown
          ? HttpResponse.json({ detail: "Down" }, { status: 500 })
          : HttpResponse.json({
              routines: [{ enabled: true }, { enabled: true }],
              permissions,
            }),
      ),
    );
    renderPage();

    const section = await findSection("Design");
    await userEvent.click(
      within(section).getByRole("button", { name: "Maria actions" }),
    );
    await userEvent.click(
      await screen.findByRole("menuitem", { name: "Fire Maria" }),
    );
    const dialog = await screen.findByRole("dialog", { name: "Fire Maria?" });
    const confirm = within(dialog).getByTestId("fire-expert-confirm");
    await waitFor(() => expect(confirm.hasAttribute("disabled")).toBe(false));
    expect(
      within(dialog).getByText(
        /^Couldn't load Maria's routines\. Those that are on stop too\./,
      ),
    ).toBeDefined();

    isDown = false;
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Try again" }),
    );
    expect(
      await within(dialog).findByText("Maria's 2 routines stop."),
    ).toBeDefined();
    expect(within(dialog).queryByText(/^Couldn't load/)).toBeNull();
  });

  it.each([
    ["offers whoever manages them to retry a failed setup", MANAGER, 1],
    ["only tells a member that a setup failed", MEMBER, 0],
  ])("%s", async (_, may, retries) => {
    permissions = may;
    experts.design = [
      teamExpert("Maria", {
        setup_status: "failed",
        setup_failures: ["Content Calendar"],
      }),
    ];
    renderPage();

    const section = await findSection("Design");
    expect(
      within(section).getByText("Couldn't install: Content Calendar"),
    ).toBeDefined();
    expect(
      within(section).queryAllByRole("button", { name: "Retry setup" }),
    ).toHaveLength(retries);
  });

  it("starts nothing for a team once the plan has ended, and still stops", async () => {
    experts.design = [
      teamExpert("Maria", {
        setup_status: "failed",
        setup_failures: ["Brief"],
      }),
      teamExpert("Jules", { paused_at: new Date("2026-12-29T00:00:00Z") }),
    ];
    servePlan("ended");
    renderPage();
    const section = await findSection("Design");
    await waitFor(() =>
      expect(
        within(section)
          .getByRole("button", { name: "Retry setup" })
          .hasAttribute("disabled"),
      ).toBe(true),
    );

    async function listActions(name: string) {
      await userEvent.click(
        within(section).getByRole("button", { name: `${name} actions` }),
      );
      await screen.findByRole("menu");
      const actions = screen
        .getAllByRole("menuitem")
        .map((item) => [
          item.textContent,
          item.getAttribute("aria-disabled") !== "true",
        ]);
      await userEvent.keyboard("{Escape}");
      await waitFor(() => expect(screen.queryByRole("menu")).toBeNull());
      return actions;
    }
    expect(await listActions("Maria")).toEqual([
      ["Pause", true],
      ["Edit budget", true],
      ["Fire Maria", true],
    ]);
    expect(await listActions("Jules")).toEqual([
      ["ResumeRead-only until Acme's plan is renewed", false],
      ["Edit budget", true],
      ["Fire Jules", true],
    ]);
  });

  it.each(["Scheduled", "Needs setup"])(
    "says that %s doesn't look at a team's experts",
    async (filter) => {
      renderPage();
      const section = await findSection("Design");
      await userEvent.click(
        screen.getByRole("button", { name: /^Filter experts/ }),
      );
      await userEvent.click(
        await screen.findByRole("menuitemradio", { name: filter }),
      );

      expect(
        await within(section).findByText(
          `“${filter}” looks at your own experts only.`,
        ),
      ).toBeDefined();
      expect(within(section).getByRole("heading").textContent).toBe(
        "DDesignexperts",
      );
      expect(within(section).queryByRole("article")).toBeNull();
      expect(
        screen.getByText(
          "None of your own experts match that search or filter.",
        ),
      ).toBeDefined();
      expect(within(section).queryByText(/sees these/)).toBeNull();
    },
  );

  it("tries again when only the team's experts fail to load", async () => {
    let isDown = true;
    server.use(
      http.get(EXPERTS_URL, () =>
        isDown
          ? HttpResponse.json({ detail: "Down" }, { status: 500 })
          : HttpResponse.json({ experts: experts.design, permissions }),
      ),
    );
    renderPage();

    const section = await findSection("Design");
    expect(
      await within(section).findByText("Couldn't load Design's experts."),
    ).toBeDefined();
    expect(screen.getByRole("heading", { name: "Yours" })).toBeDefined();

    isDown = false;
    await userEvent.click(
      within(section).getByRole("button", { name: "Try again" }),
    );
    expect(
      await within(section).findByRole("article", { name: "Maria" }),
    ).toBeDefined();
  });

  it("shows nothing about teams' experts while they are closed, and asks once", async () => {
    let answers = 0;
    server.use(
      http.get(EXPERTS_URL, () => {
        answers += 1;
        return HttpResponse.json(
          { detail: "Organizations are off" },
          { status: 403 },
        );
      }),
    );
    // As in the app, whose requests are tried again when they fail.
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: 3, retryDelay: 0 } },
    });
    render(<ExpertsPage />, { queryClient });

    await screen.findByRole("heading", { name: "Yours" });
    await waitFor(() => expect(answers).toBe(1));
    await waitFor(() => expect(queryClient.isFetching()).toBe(0));
    expect(answers).toBe(1);
    expect(screen.queryByRole("region", { name: /experts$/ })).toBeNull();
  });

  it("searches your own and the team's together", async () => {
    experts.design = [teamExpert("Maria"), teamExpert("Jules")];
    renderPage();
    await findSection("Design");

    const search = screen.getByRole("textbox", { name: "Search experts" });
    await userEvent.type(search, "jul");
    await waitFor(() =>
      expect(screen.queryByRole("article", { name: "Maria" })).toBeNull(),
    );
    expect(screen.getByRole("article", { name: "Jules" })).toBeDefined();
    expect(
      screen.queryByText("No experts match that search or filter."),
    ).toBeNull();
    expect(
      screen.getByText("None of your own experts match that search or filter."),
    ).toBeDefined();

    await userEvent.type(search, "xyz");
    const section = await findSection("Design");
    expect(
      await within(section).findByText(
        "None of Design's experts match that search or filter.",
      ),
    ).toBeDefined();
    // The heading stays, without a count.
    expect(within(section).getByRole("heading").textContent).toBe(
      "DDesignexperts",
    );
    expect(section.textContent).not.toMatch(/\d|sees these/);
    expect(
      screen.queryByText("No experts match that search or filter."),
    ).toBeNull();
  });

  it("leads to another team while a search finds nobody in this one", async () => {
    experts.sales = [teamExpert("Zara", { team_id: "sales" })];
    renderPage();
    const section = await findSection("Design");
    await userEvent.type(
      screen.getByRole("textbox", { name: "Search experts" }),
      "zara",
    );
    await within(section).findByText(/^None of Design's experts match/);

    await userEvent.click(
      within(section).getByRole("button", {
        name: "Design. Show another team's experts",
      }),
    );
    const list = await screen.findByRole("radiogroup", {
      name: "Show experts for",
    });
    await userEvent.click(within(list).getAllByRole("radio")[1]);
    const sales = await findSection("Sales");
    expect(
      await within(sales).findByRole("article", { name: "Zara" }),
    ).toBeDefined();
  });

  it.each([
    ["Design", "None of Design's experts match that search or filter."],
    [
      "Customer onboarding and renewals",
      "None of this team's experts match that search or filter.",
    ],
  ])("says that nobody of %s is paused", async (name, line) => {
    useOrgTeamStore.setState({ teams: [team("design", name)] });
    renderPage();
    const section = await findSection(name);
    await userEvent.click(
      screen.getByRole("button", { name: /^Filter experts/ }),
    );
    await userEvent.click(
      await screen.findByRole("menuitemradio", { name: "Paused" }),
    );
    expect(await within(section).findByText(line)).toBeDefined();
    expect(within(section).queryByRole("article")).toBeNull();
  });

  it("installs a workflow on the card's expert, for the team's managers", async () => {
    const added: unknown[] = [];
    server.use(
      http.get("*/api/library/agents", ({ request }) =>
        HttpResponse.json({
          agents:
            request.headers.get("X-Team-Id") === "design"
              ? [
                  {
                    id: "library-seo",
                    graph_id: "g-seo",
                    name: "SEO report",
                    description: "",
                    owner_type: "TEAM",
                    can_access_graph: true,
                  },
                ]
              : [],
          pagination: {
            total_items: 1,
            total_pages: 1,
            current_page: 1,
            page_size: 10,
          },
        }),
      ),
      http.post(
        `${EXPERTS_URL}/:expertID/workflows`,
        async ({ request, params }) => {
          added.push([params.expertID, await request.json()]);
          experts.design = [
            teamExpert("Maria", {
              workflows: [
                {
                  id: "w-seo",
                  name: "SEO report",
                  description: null,
                  store_listing_version_id: null,
                  library_agent_id: "library-seo",
                  graph_id: "g-seo",
                },
              ],
            }),
          ];
          return HttpResponse.json({
            expert: experts.design[0],
            permissions,
            workflow_id: "w-seo",
            already_there: null,
          });
        },
      ),
    );
    renderPage();
    const section = await findSection("Design");
    const card = await within(section).findByRole("article", { name: "Maria" });
    await userEvent.click(
      within(card).getByRole("button", { name: "Install workflow" }),
    );
    const picker = await screen.findByRole("dialog", {
      name: "Install a workflow on Maria",
    });
    await userEvent.click(
      await within(picker).findByRole("button", { name: "Install SEO report" }),
    );

    expect(await screen.findByText("Installed on Maria")).toBeDefined();
    expect(added).toEqual([
      ["expert-maria", { library_agent_id: "library-seo" }],
    ]);
    await waitFor(() => expect(card.textContent).toContain("1Workflows"));
  });

  it("leaves installing out for whoever doesn't manage the experts", async () => {
    permissions = MEMBER;
    renderPage();
    const section = await findSection("Design");
    const card = await within(section).findByRole("article", { name: "Maria" });
    expect(
      within(card).queryByRole("button", { name: "Install workflow" }),
    ).toBeNull();
  });

  it.each(STOPPED)(
    "installs nothing once the plan is %s, and says why",
    async (state, reason) => {
      servePlan(state);
      renderPage();
      const section = await findSection("Design");
      const card = await within(section).findByRole("article", {
        name: "Maria",
      });
      const off = await within(card).findByTestId("read-only-reason");
      expect(
        within(off)
          .getByRole("button", { name: "Install workflow" })
          .hasAttribute("disabled"),
      ).toBe(true);
      await userEvent.hover(off);
      expect((await screen.findByRole("tooltip")).textContent).toContain(
        reason,
      );
    },
  );

  it("is a row on a phone, and the list of teams a drawer", async () => {
    setScreenWidth(390);
    renderPage();

    const section = await findSection("Design");
    expect(
      within(section).getByRole("listitem", { name: "Maria" }).textContent,
    ).toBe("MariaSEO Content Manager");
    expect(
      within(section).getByText(
        "Everyone in Design sees these. Chat with a team's expert is not ready yet.",
      ),
    ).toBeDefined();

    await userEvent.click(
      within(section).getByRole("button", {
        name: "Design. Show another team's experts",
      }),
    );
    expect(
      await screen.findByRole("dialog", { name: "Show experts for" }),
    ).toBeDefined();
  });
});
