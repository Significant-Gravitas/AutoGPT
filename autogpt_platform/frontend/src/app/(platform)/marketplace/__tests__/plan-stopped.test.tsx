import userEvent from "@testing-library/user-event";
import { QueryClient } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  PLAN_LINE,
  RUNNING,
  STOPPED,
  servePlan,
} from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import {
  getListExpertsMockHandler,
  getListExpertTemplatesMockHandler,
} from "@/app/api/__generated__/endpoints/experts/experts.msw";
import { getGetV1ListCredentialsMockHandler200 } from "@/app/api/__generated__/endpoints/integrations/integrations.msw";
import { getGetV2ListOrganizationMembersMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getListCopilotSkillsMockHandler200 } from "@/app/api/__generated__/endpoints/skills/skills.msw";
import {
  getGetV2GetCreatorDetailsMockHandler,
  getGetV2GetCreatorDetailsResponseMock,
  getGetV2GetMarketplaceSkillMockHandler200,
  getGetV2GetSpecificAgentMockHandler,
  getGetV2GetSpecificAgentResponseMock,
  getGetV2ListMarketplaceSkillsMockHandler200,
  getGetV2ListStoreAgentsMockHandler,
  getGetV2ListStoreAgentsResponseMock,
  getGetV2ListStoreCreatorsMockHandler,
  getGetV2ListStoreCreatorsResponseMock,
} from "@/app/api/__generated__/endpoints/store/store.msw";
import type { Expert } from "@/app/api/__generated__/models/expert";
import type { MarketplaceSkillDetails } from "@/app/api/__generated__/models/marketplaceSkillDetails";
import { setLastUsedTeam } from "@/components/contextual/TeamPicker/helpers";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { useHireTargetStore } from "@/services/experts/hire-target";
import { useOrgTeamStore } from "@/services/org-team/store";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import {
  act,
  configure,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import { MainAgentPage } from "../components/MainAgentPage/MainAgentPage";
import { MainMarkeplacePage } from "../components/MainMarketplacePage/MainMarketplacePage";
import { MainCreatorPage } from "../creator/[creator]/components/MainCreatorPage/MainCreatorPage";
import { ExpertPage } from "../experts/[expertId]/components/ExpertPage";
import { MainSearchResultPage } from "../search/components/MainSearchResultPage/MainSearchResultPage";
import { SkillPage } from "../skills/[slug]/components/SkillPage";

// These pages wait on several queries before anything renders.
configure({ asyncUtilTimeout: 10000 });

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useRouter: () => ({ push: vi.fn(), prefetch: vi.fn(), replace: vi.fn() }),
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

const REMY: Expert = {
  id: "template-remy",
  name: "Remy",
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
};
/** The person's own, hired from the same template. */
const OWN_REMY: Expert = {
  ...REMY,
  id: "expert-remy",
  is_template: false,
  source_template_id: REMY.id,
};
const SKILL: MarketplaceSkillDetails = {
  slug: "outreach-playbook",
  name: "outreach-playbook",
  title: "Outreach playbook",
  description: "Run cold outreach that gets replies.",
  categories: ["sales"],
  required_providers: ["google"],
  install_count: 3,
  creator: null,
  creator_avatar: null,
  skill_listing_version_id: "version-1",
  body: "# Outreach playbook",
  triggers: [],
  updated_at: new Date("2026-09-07T00:00:00Z"),
};
const ONE_PAGE = {
  total_items: 1,
  total_pages: 1,
  current_page: 1,
  page_size: 20,
};
const AGENTS = getGetV2ListStoreAgentsResponseMock({
  agents: [
    {
      ...getGetV2ListStoreAgentsResponseMock().agents[0],
      slug: "keyword-finder",
      agent_graph_id: "graph-1",
      agent_name: "Keyword finder",
      creator: "rankwise",
    },
  ],
  pagination: ONE_PAGE,
});

/** The controls that are off and say why, by the name each has. */
function whatIsOff() {
  const names = screen
    .queryAllByTestId("read-only-reason")
    .flatMap((wrapper) => within(wrapper).getAllByRole("button"))
    .map((button) => {
      expect((button as HTMLButtonElement).disabled).toBe(true);
      return button.getAttribute("aria-label") ?? button.textContent;
    });
  // A list of workflows is there twice, for a phone and for a computer.
  return [...new Set(names)];
}

const theLine = () =>
  screen.queryAllByRole("button", { name: /^Ask Nicholas/ });

/** Waits until everything the page asks for is answered. */
const settle = () => waitFor(() => expect(queryClient.isFetching()).toBe(0));

beforeEach(() => {
  queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  // The day the plan ended reads without its year in the same year only.
  vi.useFakeTimers({
    toFake: ["Date"],
    now: new Date("2026-12-23T18:00:00Z"),
  });
  window.localStorage.clear();
  openCompany();
  useOrgTeamStore.setState({
    listedTeamIDs: [],
    teams: ["General", "Platform"].map((name) => ({
      id: name.toLowerCase(),
      name,
      slug: null,
      isDefault: name === "General",
      joinPolicy: "OPEN",
      orgId: "org-acme",
      memberCount: 4,
    })),
  });
  server.use(
    getListExpertsMockHandler([]),
    getListExpertTemplatesMockHandler([REMY]),
    getListCopilotSkillsMockHandler200([]),
    getGetV1ListCredentialsMockHandler200([]),
    getGetV2ListStoreAgentsMockHandler(AGENTS),
    getGetV2ListStoreCreatorsMockHandler(
      getGetV2ListStoreCreatorsResponseMock({ creators: [] }),
    ),
    getGetV2GetCreatorDetailsMockHandler(
      getGetV2GetCreatorDetailsResponseMock({ name: "Rankwise" }),
    ),
    getGetV2GetMarketplaceSkillMockHandler200(SKILL),
    getGetV2ListMarketplaceSkillsMockHandler200({
      skills: [SKILL],
      pagination: ONE_PAGE,
    }),
    getGetV2GetSpecificAgentMockHandler(
      getGetV2GetSpecificAgentResponseMock({
        agent_name: "Keyword finder",
        creator: "rankwise",
        graph_id: "graph-1",
      }),
    ),
    getGetV2ListOrganizationMembersMockHandler([
      {
        id: "member-nicholas",
        user_id: "user-nicholas",
        email: "nicholas@example.com",
        name: "Nicholas",
        is_owner: true,
        is_you: false,
        is_admin: true,
        is_billing_manager: false,
        joined_at: new Date("2026-12-01T00:00:00Z"),
      },
    ]),
    http.get("*/api/library/agents", () =>
      HttpResponse.json({ agents: [], pagination: ONE_PAGE }),
    ),
    http.get("*/api/library/agents/by-store-version/*", () =>
      HttpResponse.json(null),
    ),
    http.get("*/api/orgs/org-acme/workspaces/:teamID/experts", ({ params }) =>
      HttpResponse.json({
        experts: [],
        permissions: {
          access: "team_admin",
          can_manage: params.teamID === "platform",
          can_stop: true,
          can_chat: false,
        },
      }),
    ),
  );
});

afterEach(() => {
  useHireTargetStore.getState().forget();
  leaveCompany();
  vi.useRealTimers();
});

let queryClient: QueryClient;
const PAGES = {
  home: () => render(<MainMarkeplacePage />),
  search: () => render(<MainSearchResultPage searchTerm="key" sort="runs" />),
  creator: () => render(<MainCreatorPage params={{ creator: "rankwise" }} />),
  workflow: () =>
    render(
      <MainAgentPage
        params={{ creator: "rankwise", slug: "keyword-finder" }}
      />,
    ),
  expert: () => render(<ExpertPage />, { queryClient }),
  skill: () => render(<SkillPage slug="outreach-playbook" />),
};
type Page = keyof typeof PAGES;

const ADD = ["Add Keyword finder to General", "Change the team"];
const OFF: [Page, string[]][] = [
  ["home", ["Create an expert", "Hire", "Publish your workflows"]],
  ["search", ["Hire", ...ADD]],
  ["creator", ADD],
  ["workflow", [...ADD, "Publish your workflow"]],
  ["expert", ["Hire"]],
  ["skill", ["Install skill"]],
];

describe("The Marketplace of an organization whose plan has stopped", () => {
  it.each(OFF)(
    "offers on the %s page nothing the server refuses, and says why once",
    async (page, names) => {
      servePlan("ended");
      PAGES[page]();

      await waitFor(() =>
        expect(whatIsOff()).toEqual(expect.arrayContaining(names)),
      );
      expect(await screen.findByText(PLAN_LINE)).toBeDefined();
      expect(theLine()).toHaveLength(1);
    },
  );

  it.each(STOPPED)("says why on a button: %s", async (state, reason) => {
    servePlan(state);
    PAGES.expert();
    const off = await screen.findByTestId("read-only-reason");
    await userEvent.hover(off);
    expect((await screen.findByRole("tooltip")).textContent).toContain(reason);
  });

  it.each(RUNNING)(
    "changes nothing while work can start: %s",
    async (state) => {
      const asked = servePlan(state);
      PAGES.expert();
      const hire = await screen.findByRole<HTMLButtonElement>("button", {
        name: /^Hire/,
      });
      await settle();
      expect(asked).toHaveBeenCalled();
      expect(hire.disabled).toBe(false);
      expect(whatIsOff()).toEqual([]);
      expect(theLine()).toHaveLength(0);
    },
  );

  it("changes nothing for somebody in their own place", async () => {
    useOrgTeamStore.setState(({ orgs }) => ({
      orgs: orgs.map((org) => ({ ...org, isPersonal: true })),
    }));
    const asked = servePlan("none");
    PAGES.expert();
    const hire = await screen.findByRole<HTMLButtonElement>("button", {
      name: "Hire Remy",
    });
    await settle();
    expect(asked).not.toHaveBeenCalled();
    expect(hire.disabled).toBe(false);
    expect(whatIsOff()).toEqual([]);
  });

  it.each([
    ["AutoGPT's models", false, true],
    ["an AI connection of their own", true, false],
  ])(
    "without a plan, a chat with an expert they have runs on %s",
    async (_what, hasOwnConnection, isOff) => {
      server.use(getListExpertsMockHandler([OWN_REMY]));
      // Theirs already, so what is left is to hire for the team.
      setLastUsedTeam("org-acme", "platform");
      servePlan("none", { hasOwnConnection });
      PAGES.expert();

      if (isOff) {
        await waitFor(() => expect(whatIsOff()).toContain("Chat with Remy"));
      } else {
        // Hiring is off, so the plan is known by then.
        await waitFor(() => expect(whatIsOff()).toContain("Hire for Platform"));
        expect(
          await screen.findByRole("link", { name: "Chat with Remy" }),
        ).toBeDefined();
        expect(whatIsOff()).not.toContain("Chat with Remy");
      }
    },
  );

  it.each([
    ["ended", true],
    ["canceled", false],
    ["none", false],
  ] as const)(
    "calls a hire included with a plan they have: %s",
    async (state, isSaid) => {
      servePlan(state);
      PAGES.expert();
      await screen.findByTestId("read-only-reason");
      expect(screen.queryByText("Included with your plan") !== null).toBe(
        isSaid,
      );
      expect(screen.getByText("No extra cost")).toBeDefined();
    },
  );

  it("puts the line above the workflows when a search finds no expert", async () => {
    server.use(getListExpertTemplatesMockHandler([]));
    servePlan("ended");
    PAGES.search();
    await waitFor(() => expect(whatIsOff()).toEqual(ADD));
    await screen.findByText(PLAN_LINE);
    expect(
      theLine()[0].compareDocumentPosition(
        screen.getAllByTestId("store-card")[0],
      ) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
  });

  describe("when it stops while the page is open", () => {
    const REASON =
      "This organization's plan has ended, so you can't use this feature until it's renewed. Ask Mei to renew it.";
    const refuse = () => HttpResponse.json({ detail: REASON }, { status: 402 });

    it.each([
      ["for oneself", "general", "Hire"],
      ["for a team", "platform", "Hire for Platform"],
    ])("says the server's reason for a hire %s", async (_who, team, name) => {
      setLastUsedTeam("org-acme", team);
      // The page still thinks that work can start.
      servePlan("active");
      server.use(
        http.post("*/api/experts", refuse),
        http.post("*/api/orgs/org-acme/workspaces/:id/experts/hire", refuse),
      );
      render(
        <>
          <ExpertPage />
          <Toaster />
        </>,
      );
      await userEvent.click(await screen.findByRole("button", { name }));

      expect(
        await screen.findByText("Hiring an expert needs an active plan"),
      ).toBeDefined();
      expect(screen.getByText(REASON)).toBeDefined();
      expect(screen.queryByText(/try again/i)).toBeNull();
    });

    it.each([
      ["for oneself", "general", "Hire"],
      ["for a team", "platform", "Hire for Platform"],
    ])(
      "says it of the organization a hire %s was for, also in one's own place",
      async (_who, team, name) => {
        setLastUsedTeam("org-acme", team);
        servePlan("active");
        let answer = () => {};
        const held = new Promise<void>((resolve) => (answer = resolve));
        const refuseLate = async () => {
          await held;
          return refuse();
        };
        server.use(
          http.post("*/api/experts", refuseLate),
          http.post(
            "*/api/orgs/org-acme/workspaces/:id/experts/hire",
            refuseLate,
          ),
        );
        render(
          <>
            <ExpertPage />
            <Toaster />
          </>,
        );
        try {
          await userEvent.click(await screen.findByRole("button", { name }));
          act(() =>
            useOrgTeamStore.setState(({ orgs }) => ({
              activeOrgID: "org-lee",
              personalOrgID: "org-lee",
              orgs: [
                ...orgs,
                { ...orgs[0], id: "org-lee", name: "Lee", isPersonal: true },
              ],
            })),
          );
        } finally {
          answer();
        }

        // "This organization" would be one's own place by now.
        expect(
          await screen.findByText(
            REASON.replace("This organization's", "Acme's"),
          ),
        ).toBeDefined();
        expect(screen.queryByRole("link", { name: "See plans" })).toBeNull();
      },
    );
  });

  it("has nobody install a workflow or a skill on an expert they have", async () => {
    server.use(getListExpertsMockHandler([OWN_REMY]));
    servePlan("ended");
    PAGES.workflow();
    await waitFor(() => expect(whatIsOff()).toContain("Install on Expert…"));
    expect(
      screen.getByRole<HTMLButtonElement>("button", { name: "Download here" })
        .disabled,
    ).toBe(false);
  });

  it("keeps an installed skill's connecting off too, with one line on the page", async () => {
    server.use(
      getListCopilotSkillsMockHandler200([
        { name: SKILL.slug, description: "" } as never,
      ]),
      getListExpertsMockHandler([OWN_REMY]),
    );
    servePlan("ended");
    PAGES.skill();
    await waitFor(() =>
      expect(whatIsOff()).toEqual(["Install for an expert", "Connect"]),
    );
    await waitFor(() => expect(theLine()).toHaveLength(1));
  });

  it("says it for an installed skill of which only the connecting is off", async () => {
    server.use(
      getListCopilotSkillsMockHandler200([
        { name: SKILL.slug, description: "" } as never,
      ]),
    );
    servePlan("ended");
    PAGES.skill();
    await waitFor(() => expect(whatIsOff()).toEqual(["Connect"]));
    await waitFor(() => expect(theLine()).toHaveLength(1));
  });

  it("says nothing of the plan where nothing is off", async () => {
    // Theirs already, and they may hire for no team; on their own AI connection
    // the chat works.
    useOrgTeamStore.setState({ teams: [] });
    server.use(getListExpertsMockHandler([OWN_REMY]));
    servePlan("none", { hasOwnConnection: true });
    PAGES.expert();
    expect(
      await screen.findByRole("link", { name: "Chat with Remy" }),
    ).toBeDefined();
    expect(theLine()).toHaveLength(0);
    expect(whatIsOff()).toEqual([]);
  });
});
