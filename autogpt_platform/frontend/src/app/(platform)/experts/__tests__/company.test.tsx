import {
  getArchiveExpertMockHandler,
  getGetExpertDetachPreviewMockHandler,
  getListExpertSetupItemsMockHandler,
  getListExpertsMockHandler,
  getListExpertsMockHandler401,
} from "@/app/api/__generated__/endpoints/experts/experts.msw";
import {
  getGetV2GetOrganizationPlanStatusMockHandler,
  getGetV2ListOrganizationMembersMockHandler,
  getGetV2ListOrganizationMembersMockHandler422,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetPlatformConfigMockHandler } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import { getGetV1ListExecutionSchedulesForAUserMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import type { Expert } from "@/app/api/__generated__/models/expert";
import { setLastUsedTeam } from "@/components/contextual/TeamPicker/helpers";
import { server } from "@/mocks/mock-server";
import { useHireTargetStore } from "@/services/experts/hire-target";
import { useOrgTeamStore } from "@/services/org-team/store";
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
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";
import ExpertsPage from "../page";

// The Experts page inside a company: whose the experts are, and rows on a
// phone. What the cards themselves do is in main.test.tsx.

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-lee" },
    isLoggedIn: true,
    isUserLoading: false,
  }),
}));

function makeExpert(name: string, over: Partial<Expert> = {}): Expert {
  return {
    id: `expert-${name.toLowerCase()}`,
    name,
    avatar_url: null,
    role: "Ops",
    job_title: "Executive Assistant",
    tagline: null,
    bio: null,
    skills: [],
    identity: "",
    voice_preferences: "",
    boundaries: "",
    protected_soul_rules: [],
    is_template: false,
    source_template_id: null,
    is_archived: false,
    workflows: [],
    ...over,
  };
}

function serveTeams(...names: string[]) {
  useOrgTeamStore.setState({
    teams: names.map((name) => ({
      id: name,
      name,
      slug: null,
      isDefault: name === "General",
      joinPolicy: "OPEN",
      orgId: "org-acme",
    })),
  });
}

const FRANKIE = makeExpert("Frankie");
const ALEX = makeExpert("Alex", { job_title: "Product Manager" });
const NINE = "Ada Ben Cleo Dan Eve Finn Gus Hal Ivy".split(" ");

function serveRole(isOwner: boolean) {
  server.use(
    getGetV2ListOrganizationMembersMockHandler([
      {
        id: "member-lee",
        user_id: "user-lee",
        email: "lee@example.com",
        name: "Lee",
        is_owner: isOwner,
        is_admin: false,
        is_billing_manager: false,
        is_you: true,
        joined_at: new Date("2026-12-01T00:00:00Z"),
      },
    ]),
  );
}

function setScreenWidth(width: number) {
  window.innerWidth = width;
  window.dispatchEvent(new Event("resize"));
}

const COMPUTER = window.innerWidth;

beforeEach(() => {
  window.localStorage.clear();
  openCompany();
  serveTeams("General");
  serveRole(false);
  server.use(
    getListExpertsMockHandler([FRANKIE, ALEX]),
    getListExpertSetupItemsMockHandler([]),
    getGetV1ListExecutionSchedulesForAUserMockHandler([]),
    getGetPlatformConfigMockHandler({ payment_enabled: false }),
    // Teams' experts are in team-section.test.tsx; here they are closed.
    http.get("*/api/orgs/org-acme/workspaces/:teamID/experts", () =>
      HttpResponse.json({ detail: "Organizations are off" }, { status: 403 }),
    ),
  );
});

afterEach(() => {
  leaveCompany();
  setScreenWidth(COMPUTER);
});

describe("The Experts page in a company", () => {
  it("names the company, and says whose the experts are", async () => {
    render(<ExpertsPage />);

    const heading = await screen.findByRole("heading", { name: "Yours" });
    expect(heading.parentElement?.textContent).toBe("Yours3");
    expect(
      screen.getByText("Otto and the experts you can use at Acme."),
    ).toBeDefined();
    expect(
      screen.getByText("Built in. Everyone at Acme has Otto."),
    ).toBeDefined();
    expect(
      await screen.findByText(
        "Only you can use these. They are deleted if you leave Acme.",
      ),
    ).toBeDefined();
  });

  it("says nothing about leaving to the owner", async () => {
    const queryClient = new QueryClient();
    render(<ExpertsPage />, { queryClient });
    // Read as a member first: until the server says who you are, the line is
    // the owner's, and proves nothing.
    await screen.findByText(
      "Only you can use these. They are deleted if you leave Acme.",
    );

    serveRole(true);
    await act(() => queryClient.invalidateQueries());

    expect(await screen.findByText("Only you can use these.")).toBeDefined();
    expect(screen.queryByText(/deleted if you leave/)).toBeNull();
  });

  it("says nothing about whose they are until it knows who is asking", async () => {
    let answer = () => {};
    const isAnswered = new Promise<void>((resolve) => (answer = resolve));
    server.use(
      getGetV2ListOrganizationMembersMockHandler(async () => {
        await isAnswered;
        return [];
      }),
    );
    render(<ExpertsPage />);

    try {
      await screen.findByRole("link", { name: "View Frankie" });
      expect(screen.queryByText(/Only you can use these/)).toBeNull();
    } finally {
      answer();
    }
    expect(await screen.findByText(/Only you can use these/)).toBeDefined();
  });

  const ANY_TEAM =
    "Only you can use these. Leaving a team deletes the ones you hired or created in it.";

  it.each([
    [
      "in one more team",
      ["General", "Design"],
      "Only you can use these. Leaving Design deletes the ones you hired or created in it.",
    ],
    ["in several teams", ["General", "Design", "Sales"], ANY_TEAM],
    ["whose teams couldn't be read", [], ANY_TEAM],
  ])("says what leaving deletes to someone %s", async (_, teams, sentence) => {
    const queryClient = new QueryClient();
    serveTeams(...teams);
    render(<ExpertsPage />, { queryClient });
    expect(
      await screen.findByText(`${sentence} Leaving Acme deletes them all.`),
    ).toBeDefined();

    // The owner can leave a team, and not the company.
    serveRole(true);
    await act(() => queryClient.invalidateQueries());
    expect(await screen.findByText(sentence)).toBeDefined();
  });

  it("warns of the most when it can't read who is asking", async () => {
    server.use(getGetV2ListOrganizationMembersMockHandler422());
    render(<ExpertsPage />);
    expect(
      await screen.findByText(`${ANY_TEAM} Leaving Acme deletes them all.`),
    ).toBeDefined();
  });

  it("says nothing about whose they are until the teams have loaded", async () => {
    useOrgTeamStore.setState({ teams: [], isLoaded: false, isOrgOpen: true });
    render(<ExpertsPage />);
    await screen.findByRole("link", { name: "View Frankie" });
    expect(screen.queryByText(/Only you can use these/)).toBeNull();

    act(() => {
      serveTeams("General");
      useOrgTeamStore.setState({ isLoaded: true });
    });
    expect(await screen.findByText(/deleted if you leave/)).toBeDefined();
  });

  it("offers the marketplace when nobody is hired here", async () => {
    server.use(getListExpertsMockHandler([]));
    render(<ExpertsPage />);

    expect(
      await screen.findByText("No hired experts at Acme yet"),
    ).toBeDefined();
    expect(
      screen.getByText(
        "Experts you hired somewhere else stay there. Hire one here and only you can use it.",
      ),
    ).toBeDefined();
    expect(
      screen
        .getByRole("link", { name: "Browse the Marketplace" })
        .getAttribute("href"),
    ).toBe("/marketplace");
    expect(
      screen.queryByRole("textbox", { name: "Search experts" }),
    ).toBeNull();
  });

  it("says that your experts didn't load", async () => {
    server.use(getListExpertsMockHandler401());
    render(<ExpertsPage />);

    expect(
      await screen.findByText("We could not load your experts."),
    ).toBeDefined();
    expect(screen.getByRole("link", { name: "View Otto" })).toBeDefined();
    expect(screen.queryByRole("heading", { name: "Yours" })).toBeNull();
    expect(
      screen.queryByRole("textbox", { name: "Search experts" }),
    ).toBeNull();
  });

  it("says nothing about a team's experts under a search before they have loaded", async () => {
    let isDown = true;
    let asked = 0;
    let answer = () => {};
    server.use(
      http.get("*/api/orgs/org-acme/workspaces/General/experts", async () => {
        asked += 1;
        await new Promise<void>((resolve) => {
          answer = resolve;
        });
        return isDown
          ? HttpResponse.json({ detail: "Down" }, { status: 500 })
          : HttpResponse.json({
              experts: [],
              permissions: {
                access: "team_admin",
                can_manage: true,
                can_stop: true,
                can_chat: false,
              },
            });
      }),
    );
    onTestFinished(() => answer());
    const ofYourOwn = "None of your own experts match that search or filter.";
    const nobodyThere = "General has no experts yet.";
    render(<ExpertsPage />);
    await screen.findByRole("button", { name: "Alex actions" });
    await userEvent.type(
      screen.getByRole("textbox", { name: "Search experts" }),
      "nobody",
    );

    // On their way.
    expect(await screen.findByText(ofYourOwn)).toBeDefined();
    expect(screen.queryByText(nobodyThere)).toBeNull();

    // Not loaded, which a search doesn't hide.
    await waitFor(() => expect(asked).toBe(1));
    answer();
    await screen.findByText("Couldn't load General's experts.");
    expect(screen.getByText(ofYourOwn)).toBeDefined();

    // Nor does a filter that only looks at your own.
    async function filterBy(name: string) {
      await userEvent.click(
        screen.getByRole("button", { name: /^Filter experts/ }),
      );
      await userEvent.click(await screen.findByRole("menuitemradio", { name }));
    }
    await filterBy("Scheduled");
    await screen.findByText("“Scheduled” looks at your own experts only.");
    expect(screen.getByText("Couldn't load General's experts.")).toBeDefined();
    expect(screen.getByRole("button", { name: "Try again" })).toBeDefined();
    await filterBy("All experts");

    // On their way again.
    isDown = false;
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    await waitFor(() =>
      expect(screen.queryByText("Couldn't load General's experts.")).toBeNull(),
    );
    expect(screen.getByText(ofYourOwn)).toBeDefined();

    // There is nobody.
    await waitFor(() => expect(asked).toBe(2));
    answer();
    expect(await screen.findByText(nobodyThere)).toBeDefined();
    expect(screen.getByText(ofYourOwn)).toBeDefined();
    // One line, without the box that leads to hiring.
    expect(screen.queryByText(/^Hire one|not possible yet/)).toBeNull();
  });

  it("takes the team shown along to the Marketplace before it has answered", async () => {
    serveTeams("General", "Sales", "Design");
    setLastUsedTeam("org-acme", "Sales");
    let answer = () => {};
    server.use(
      http.get("*/api/orgs/org-acme/workspaces/Design/experts", async () => {
        await new Promise<void>((resolve) => {
          answer = resolve;
        });
        return HttpResponse.json({ experts: [], permissions: {} });
      }),
      http.get("*/api/orgs/org-acme/workspaces/Sales/experts", () =>
        HttpResponse.json({ experts: [], permissions: { can_manage: true } }),
      ),
    );
    onTestFinished(() => {
      answer();
      useHireTargetStore.getState().forget();
    });
    render(<ExpertsPage />);
    await userEvent.click(
      await screen.findByRole("button", {
        name: "Sales. Show another team's experts",
      }),
    );
    await userEvent.click(await screen.findByRole("radio", { name: /Design/ }));
    await userEvent.click(screen.getByRole("link", { name: "Hire expert" }));
    expect(useHireTargetStore.getState().chosen).toEqual({
      orgID: "org-acme",
      ids: ["Design"],
    });
  });

  it("speaks of all experts once it is known that no team is shown", async () => {
    render(<ExpertsPage />);
    await screen.findByRole("button", { name: "Alex actions" });
    act(() => useOrgTeamStore.setState({ isLoaded: false }));
    await userEvent.type(
      screen.getByRole("textbox", { name: "Search experts" }),
      "nobody",
    );
    expect(
      await screen.findByText(
        "None of your own experts match that search or filter.",
      ),
    ).toBeDefined();
    act(() => useOrgTeamStore.setState({ isLoaded: true }));
    expect(
      await screen.findByText("No experts match that search or filter."),
    ).toBeDefined();
  });

  it("starts nothing once the plan has ended, and still lets you fire", async () => {
    server.use(
      getListExpertsMockHandler([
        {
          ...FRANKIE,
          setup_status: "failed",
          source_template_id: "template-frankie",
          schedules_paused_at: new Date("2026-12-20T00:00:00Z"),
        },
        ALEX,
      ]),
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
    render(<ExpertsPage />);

    await screen.findByRole("button", { name: "Alex actions" });
    await waitFor(() =>
      expect(
        screen
          .getByRole("button", { name: "Hire expert" })
          .hasAttribute("disabled"),
      ).toBe(true),
    );
    expect(
      screen
        .getByRole("button", { name: "Create an expert" })
        .hasAttribute("disabled"),
    ).toBe(true);
    for (const name of [
      "Chat",
      "Install workflow",
      "Retry setup",
      "Resume schedules",
    ]) {
      for (const button of screen.getAllByRole("button", { name })) {
        expect(button.hasAttribute("disabled")).toBe(true);
      }
    }
    expect(
      screen
        .getByRole("button", { name: "Alex actions" })
        .hasAttribute("disabled"),
    ).toBe(false);
  });
});

describe("The Experts page in a company, on a phone", () => {
  beforeEach(() => setScreenWidth(390));

  it("shows a row for each expert, Otto first", async () => {
    server.use(
      getListExpertsMockHandler([
        FRANKIE,
        { ...ALEX, last_run_status: "FAILED" },
      ]),
    );
    render(<ExpertsPage />);

    await screen.findByRole("listitem", { name: "Alex" });
    const rows = screen.getAllByRole("listitem");
    expect(rows.map((row) => row.textContent)).toEqual([
      "OttoHead of AI · built in",
      "FrankieExecutive Assistant",
      "AlexNeeds youProduct Manager",
    ]);
    expect(
      within(rows[1])
        .getByRole("link", { name: "View Frankie" })
        .getAttribute("href"),
    ).toBe("/experts/expert-frankie");
    expect(
      screen.queryByRole("textbox", { name: "Search experts" }),
    ).toBeNull();
    expect(screen.queryByRole("button", { name: "Search experts" })).toBeNull();
  });

  it("opens a chat from a row", async () => {
    render(<ExpertsPage />);

    await userEvent.click(
      await screen.findByRole("button", { name: "Chat with Alex" }),
    );
    expect(
      await screen.findByRole("dialog", { name: /Chat with Alex/ }),
    ).toBeDefined();
  });

  it("fires from a row's dots, which start with its connections", async () => {
    const fired = vi.fn();
    server.use(
      getGetExpertDetachPreviewMockHandler({
        schedule_names: [],
        trigger_names: [],
      }),
      getArchiveExpertMockHandler(() => fired()),
    );
    render(<ExpertsPage />);

    await userEvent.click(
      await screen.findByRole("button", { name: "Alex actions" }),
    );
    const items = await screen.findAllByRole("menuitem");
    expect(items.map((item) => item.textContent)).toEqual([
      "Connections",
      "Edit budget",
      "Fire Alex",
    ]);
    expect(items[0].getAttribute("href")).toBe(
      "/experts/expert-alex?tab=integrations",
    );

    await userEvent.click(items[2]);
    const confirm = await screen.findByTestId("fire-expert-confirm");
    await waitFor(() => expect(confirm.hasAttribute("disabled")).toBe(false));
    await userEvent.click(confirm);
    await waitFor(() => expect(fired).toHaveBeenCalledOnce());
  });

  it("keeps a search in sight when the window gets narrow", async () => {
    setScreenWidth(COMPUTER);
    render(<ExpertsPage />);
    await screen.findByRole("link", { name: "View Frankie" });
    await userEvent.type(
      screen.getByRole("textbox", { name: "Search experts" }),
      "alex",
    );
    act(() => setScreenWidth(390));

    await screen.findByRole("listitem", { name: "Alex" });
    const search = screen.getByRole("textbox", { name: "Search experts" });
    expect(screen.queryByRole("listitem", { name: "Frankie" })).toBeNull();
    await userEvent.clear(search);
    expect(
      await screen.findByRole("listitem", { name: "Frankie" }),
    ).toBeDefined();
  });

  it("keeps the button of an open search when an expert is fired", async () => {
    let names = NINE;
    server.use(
      getListExpertsMockHandler(() => names.map((name) => makeExpert(name))),
    );
    const queryClient = new QueryClient();
    render(<ExpertsPage />, { queryClient });
    const toggle = await screen.findByRole("button", {
      name: "Search experts",
    });
    await userEvent.click(toggle);

    names = NINE.slice(1);
    await act(() => queryClient.invalidateQueries());
    await waitFor(() =>
      expect(screen.queryByRole("listitem", { name: "Ada" })).toBeNull(),
    );
    await userEvent.click(
      screen.getByRole("button", { name: "Search experts" }),
    );
    expect(
      screen.queryByRole("textbox", { name: "Search experts" }),
    ).toBeNull();
  });

  it("folds the search away until there are more than eight experts", async () => {
    server.use(getListExpertsMockHandler(NINE.map((name) => makeExpert(name))));
    render(<ExpertsPage />);

    const toggle = await screen.findByRole("button", {
      name: "Search experts",
    });
    await userEvent.click(toggle);
    await userEvent.type(
      screen.getByRole("textbox", { name: "Search experts" }),
      "cleo",
    );
    await waitFor(() =>
      expect(
        screen
          .getAllByRole("listitem")
          .map((row) => row.getAttribute("aria-label")),
      ).toEqual(["Cleo"]),
    );
    await userEvent.type(
      screen.getByRole("textbox", { name: "Search experts" }),
      "patra",
    );
    expect(
      await screen.findByText("No experts match that search or filter."),
    ).toBeDefined();
    expect(screen.queryByRole("heading", { name: "Yours" })).toBeNull();

    // Folding it away brings everybody back.
    await userEvent.click(toggle);
    expect(await screen.findAllByRole("listitem")).toHaveLength(10);
  });
});
