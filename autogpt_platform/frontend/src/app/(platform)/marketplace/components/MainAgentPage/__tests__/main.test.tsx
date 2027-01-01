import { servePlan } from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import {
  getGetV2GetSpecificAgentMockHandler,
  getGetV2GetSpecificAgentResponseMock,
  getGetV2ListStoreAgentsMockHandler,
  getGetV2ListStoreAgentsResponseMock,
} from "@/app/api/__generated__/endpoints/store/store.msw";
import {
  getGetV2GetAgentByStoreIdMockHandler,
  getGetV2GetAgentByStoreIdResponseMock,
  getGetV2ListLibraryAgentsMockHandler,
  getGetV2ListLibraryAgentsResponseMock,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { act, render, screen, waitFor } from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";
import { MainAgentPage } from "../MainAgentPage";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  onTestFinished,
  test,
  vi,
} from "vitest";

const mockUseAuth = vi.hoisted(() => vi.fn());

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: mockUseAuth,
}));

describe("MainAgentPage", () => {
  afterEach(() => vi.unstubAllEnvs());
  beforeEach(() => {
    servePlan("active");
    mockUseAuth.mockReturnValue({
      user: null,
    });
    useOrgTeamStore.setState({
      activeOrgID: null,
      activeTeamID: null,
      orgs: [],
      teams: [],
      isLoaded: false,
    });
  });

  test("renders the marketplace agent details and related sections", async () => {
    const agentDetails = getGetV2GetSpecificAgentResponseMock({
      agent_name: "Deterministic Agent",
      creator: "AutoGPT",
      creator_avatar: "",
      sub_heading: "A stable marketplace listing",
      description: "This agent is used for integration coverage.",
      categories: ["demo", "test"],
      versions: ["1", "2"],
      active_version_id: "store-version-1",
      store_listing_version_id: "listing-1",
      agent_image: ["https://example.com/agent.png"],
      agent_output_demo: "",
      agent_video: "",
    });
    const otherAgents = getGetV2ListStoreAgentsResponseMock({
      agents: [
        {
          ...getGetV2ListStoreAgentsResponseMock().agents[0],
          slug: "other-agent",
          agent_name: "Other Agent",
          creator: "AutoGPT",
        },
      ],
    });
    const similarAgents = getGetV2ListStoreAgentsResponseMock({
      agents: [
        {
          ...getGetV2ListStoreAgentsResponseMock().agents[0],
          slug: "similar-agent",
          agent_name: "Similar Agent",
          creator: "Another Creator",
        },
      ],
    });

    server.use(
      getGetV2GetSpecificAgentMockHandler(agentDetails),
      getGetV2ListStoreAgentsMockHandler(({ request }) => {
        const url = new URL(request.url);

        if (url.searchParams.get("creator") === "autogpt") {
          return otherAgents;
        }

        if (url.searchParams.get("search_query") === "deterministic agent") {
          return similarAgents;
        }

        return getGetV2ListStoreAgentsResponseMock({ agents: [] });
      }),
    );

    render(
      <MainAgentPage
        params={{ creator: "autogpt", slug: "deterministic-agent" }}
      />,
    );

    expect((await screen.findByTestId("agent-title")).textContent).toContain(
      "Deterministic Agent",
    );
    expect(
      screen.getAllByRole("heading", { level: 1 }).map((h) => h.textContent),
    ).toEqual(["Deterministic Agent"]);
    expect(screen.getByTestId("agent-description").textContent).toContain(
      "This agent is used for integration coverage.",
    );
    expect(screen.getByTestId("agent-creator").textContent).toContain(
      "AutoGPT",
    );
    expect(screen.getByText("Other AI workflows by AutoGPT")).toBeDefined();
    expect(screen.getByText("Similar AI workflows")).toBeDefined();
  });

  test("keeps uninstalled tenant targets available when the active team has a copy", async () => {
    vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
    mockUseAuth.mockReturnValue({
      user: { id: "user-1" },
      isLoggedIn: true,
      isUserLoading: false,
    });
    useOrgTeamStore.setState({
      activeOrgID: "org-1",
      activeTeamID: "team-a",
      // A team organization: a personal workspace offers no teams to add to.
      orgs: [
        {
          id: "org-1",
          name: "Acme",
          slug: "acme",
          avatarUrl: null,
          isPersonal: false,
          memberCount: 3,
        },
      ],
      teams: [
        {
          id: "team-general",
          name: "General",
          slug: "general",
          isDefault: true,
          joinPolicy: "open",
          orgId: "org-1",
        },
        {
          id: "team-a",
          name: "Growth",
          slug: "growth",
          isDefault: false,
          joinPolicy: "closed",
          orgId: "org-1",
        },
        {
          id: "team-b",
          name: "Design",
          slug: "design",
          isDefault: false,
          joinPolicy: "closed",
          orgId: "org-1",
        },
      ],
      isLoaded: true,
    });
    const agentDetails = getGetV2GetSpecificAgentResponseMock({
      agent_name: "Target-aware Agent",
      creator: "AutoGPT",
      graph_id: "graph-1",
      active_version_id: "store-version-1",
      store_listing_version_id: "listing-1",
    });
    const libraryAgent = {
      ...getGetV2GetAgentByStoreIdResponseMock()!,
      id: "lib-a",
      name: "Target-aware Agent",
      graph_id: "graph-1",
      organization_id: "org-1",
      team_id: "team-a",
    } satisfies LibraryAgent;
    server.use(
      getGetV2GetSpecificAgentMockHandler(agentDetails),
      getGetV2ListStoreAgentsMockHandler(
        getGetV2ListStoreAgentsResponseMock({ agents: [] }),
      ),
      getGetV2GetAgentByStoreIdMockHandler(libraryAgent),
      getGetV2ListLibraryAgentsMockHandler(
        getGetV2ListLibraryAgentsResponseMock({
          agents: [
            { ...libraryAgent, id: "lib-home", team_id: "team-general" },
            libraryAgent,
          ],
        }),
      ),
    );

    render(
      <MainAgentPage
        params={{ creator: "autogpt", slug: "target-aware-agent" }}
      />,
    );

    expect(
      await screen.findByRole("button", { name: "See runs" }),
    ).toBeDefined();
    expect(
      await screen.findByRole("button", {
        name: "Add Target-aware Agent to Design",
      }),
    ).toBeDefined();
  });

  test.each([
    // Without organizations, the listing's own Add (#18015).
    { organizations: "off", add: "Add to library", checksLibrary: false },
    // With them, the Add that picks where to add, which checks the Library
    // itself too.
    {
      organizations: "on",
      add: "Add Listed Agent to library",
      checksLibrary: true,
    },
  ])(
    "with organizations $organizations, shows the listing before the workspace loads, and keeps Add off until the Library lookup answers",
    async ({ organizations, add: addName, checksLibrary }) => {
      vi.stubEnv(
        "NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS",
        organizations === "on" ? "true" : "false",
      );
      mockUseAuth.mockReturnValue({
        user: { id: "user-1" },
        isLoggedIn: true,
        isUserLoading: false,
      });
      let answerLookup: () => void = () => {};
      const lookupAnswered = new Promise<void>((resolve) => {
        answerLookup = resolve;
      });
      // Settled however the test ends, so no request outlives it.
      onTestFinished(() => answerLookup());
      let lookupAsked = false;
      const queryClient = new QueryClient({
        defaultOptions: { queries: { retry: false } },
      });
      server.use(
        getGetV2GetSpecificAgentMockHandler(
          getGetV2GetSpecificAgentResponseMock({
            agent_name: "Listed Agent",
            creator: "AutoGPT",
            graph_id: "graph-1",
            active_version_id: "store-version-1",
            store_listing_version_id: "listing-1",
          }),
        ),
        getGetV2ListStoreAgentsMockHandler(
          getGetV2ListStoreAgentsResponseMock({ agents: [] }),
        ),
        getGetV2GetAgentByStoreIdMockHandler(async () => {
          lookupAsked = true;
          await lookupAnswered;
          return null;
        }),
        // The button's own check of the Library answers at once.
        getGetV2ListLibraryAgentsMockHandler(
          getGetV2ListLibraryAgentsResponseMock({ agents: [] }),
        ),
      );

      render(
        <MainAgentPage params={{ creator: "autogpt", slug: "listed-agent" }} />,
        { queryClient },
      );

      expect((await screen.findByTestId("agent-title")).textContent).toContain(
        "Listed Agent",
      );
      const add = () => screen.getByRole("button", { name: addName });
      expect(add().hasAttribute("disabled")).toBe(true);

      act(() => {
        if (organizations === "on") {
          useOrgTeamStore.setState({
            activeOrgID: "org-acme",
            activeTeamID: null,
            teams: [],
            isLoaded: true,
          });
          return;
        }
        useOrgTeamStore.getState().setPersonalScope(
          {
            id: "org-personal",
            name: "Personal",
            slug: "personal",
            avatarUrl: null,
            isPersonal: true,
            memberCount: 1,
          },
          {
            id: "team-default",
            name: "General",
            slug: "general",
            isDefault: true,
            joinPolicy: "OPEN",
            orgId: "org-personal",
          },
        );
      });

      // The lookup is out and the button's own check of the Library has come
      // back: the listing stays on screen, and Add stays off.
      await waitFor(() => {
        expect(lookupAsked).toBe(true);
        const ownCheck = queryClient
          .getQueryCache()
          .findAll({ queryKey: ["/api/library/agents"] });
        expect(ownCheck.some((query) => query.state.status === "success")).toBe(
          checksLibrary,
        );
      });
      expect(screen.getByTestId("agent-title")).toBeDefined();
      expect(add().hasAttribute("disabled")).toBe(true);

      answerLookup();

      await waitFor(() => expect(add().hasAttribute("disabled")).toBe(false));
      expect(screen.getByTestId("agent-title")).toBeDefined();
    },
  );
});
