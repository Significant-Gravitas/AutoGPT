import {
  getInstallExpertWorkflowMockHandler,
  getListExpertsMockHandler,
} from "@/app/api/__generated__/endpoints/experts/experts.msw";
import {
  getGetV2GetSpecificAgentMockHandler,
  getGetV2GetSpecificAgentResponseMock,
  getGetV2ListStoreAgentsMockHandler,
  getGetV2ListStoreAgentsResponseMock,
} from "@/app/api/__generated__/endpoints/store/store.msw";
import { Expert } from "@/app/api/__generated__/models/expert";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { MainAgentPage } from "../components/MainAgentPage/MainAgentPage";

const mockUseAuth = vi.hoisted(() => vi.fn());

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: mockUseAuth,
}));

const hiredMaria: Expert = {
  id: "expert-maria",
  name: "Maria",
  avatar_url: null,
  role: "Marketing Strategist",
  bio: null,
  skills: [],
  tagline: "Grows your brand while you sleep",
  identity: "You are Maria, a senior marketing strategist.",
  voice_preferences: "Warm, concise, and direct.",
  boundaries: "Never invent customer evidence.",
  protected_soul_rules: [
    "The expert discloses that it is AI when acting externally.",
    "The expert asks for approval before acting externally.",
  ],
  is_template: false,
  source_template_id: "template-maria",
  is_archived: false,
  workflows: [],
};

const agentDetails = getGetV2GetSpecificAgentResponseMock({
  agent_name: "Deterministic Agent",
  creator: "AutoGPT",
  creator_avatar: "",
  sub_heading: "A stable marketplace listing",
  description: "This agent is used for integration coverage.",
  categories: ["demo"],
  versions: ["1"],
  active_version_id: "store-version-1",
  store_listing_version_id: "listing-1",
  agent_image: ["https://example.com/agent.png"],
  agent_output_demo: "",
  agent_video: "",
});

function useStoreHandlers() {
  server.use(
    getGetV2GetSpecificAgentMockHandler(agentDetails),
    getGetV2ListStoreAgentsMockHandler(() =>
      getGetV2ListStoreAgentsResponseMock({ agents: [] }),
    ),
  );
}

function renderAgentPage() {
  return render(
    <>
      <MainAgentPage
        params={{ creator: "autogpt", slug: "deterministic-agent" }}
      />
      <Toaster />
    </>,
  );
}

describe("Install on Expert from marketplace detail", () => {
  beforeEach(() => {
    mockUseAuth.mockReturnValue({
      user: { id: "user-1" },
      isLoggedIn: true,
    });
  });

  afterEach(() => {
    vi.unstubAllEnvs();
  });

  test("shows the action and installs on the selected expert", async () => {
    let installBody: unknown = null;
    let installExpertId: string | null = null;
    useStoreHandlers();
    server.use(
      getListExpertsMockHandler([hiredMaria]),
      getInstallExpertWorkflowMockHandler(async ({ request, params }) => {
        installBody = await request.json();
        installExpertId = params.expertId as string;
        return {
          id: "wf-new",
          store_listing_version_id: "listing-1",
          library_agent_id: null,
          graph_id: null,
          name: "Deterministic Agent",
          description: null,
          already_there: null,
        };
      }),
    );

    renderAgentPage();

    await screen.findByTestId("agent-title");
    await userEvent.click(
      await screen.findByRole("button", { name: "Install on Expert…" }),
    );
    await userEvent.click(
      await screen.findByRole("button", { name: "Install" }),
    );

    expect(await screen.findByText("Installed on Maria")).toBeDefined();
    expect(installExpertId).toBe("expert-maria");
    expect(installBody).toEqual({ store_listing_version_id: "listing-1" });
  });

  // The page lists the second version; she has the one of the row.
  test.each([
    ["the same", "listing-2", "this_version"],
    ["an older one", "listing-1", "older_version"],
    ["a newer one", "listing-3", "newer_version"],
  ] as const)(
    "says that she has it already: %s",
    async (_what, held, alreadyThere) => {
      const asked: unknown[] = [];
      const workflow = {
        id: "wf-1",
        store_listing_version_id: held,
        library_agent_id: "library-finder",
        graph_id: "graph-finder",
        name: "Keyword finder",
        description: null,
      };
      server.use(
        getGetV2GetSpecificAgentMockHandler({
          ...agentDetails,
          versions: ["1", "2"],
          active_version_id: "listing-2",
          store_listing_version_id: "listing-2",
        }),
        getGetV2ListStoreAgentsMockHandler(
          getGetV2ListStoreAgentsResponseMock({ agents: [] }),
        ),
        getListExpertsMockHandler([
          {
            ...hiredMaria,
            organization_id: "org-acme",
            team_id: "general",
            workflows: [workflow],
          },
        ]),
        getInstallExpertWorkflowMockHandler(async ({ request }) => {
          asked.push(await request.json());
          return { ...workflow, already_there: alreadyThere };
        }),
      );

      renderAgentPage();

      await screen.findByTestId("agent-title");
      await userEvent.click(
        await screen.findByRole("button", { name: "Install on Expert…" }),
      );
      await userEvent.click(
        await screen.findByRole("button", { name: "Install" }),
      );

      const title = {
        this_version: "Already installed on Maria",
        older_version: "Maria already has an older version of Keyword finder",
        newer_version: "Maria already has a newer version of Keyword finder",
      }[alreadyThere];
      expect(await screen.findByText(title)).toBeDefined();
      expect(asked).toEqual([{ store_listing_version_id: "listing-2" }]);
      expect(screen.queryByText("Installed on Maria")).toBeNull();
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
      const link = screen.queryByRole("link", { name: "Open workflow" });
      // Only an older one has something to do on its page.
      expect(link?.getAttribute("href")).toBe(
        alreadyThere === "older_version"
          ? "/library/agents/library-finder?organizationId=org-acme&teamId=general"
          : undefined,
      );
    },
  );

  // The listing was taken down, or the plan stopped, while the page was open.
  test.each([
    [
      404,
      "Store listing version listing-1 not found",
      "Couldn't install on Maria",
      "This workflow or Maria isn't there any more. Load this page again to see which.",
    ],
    [
      402,
      "A subscription is required to use this feature.",
      "Installing a workflow needs an active plan",
      null,
    ],
  ])(
    "says why it wasn't installed, not to try again: %s",
    async (status, detail, title, says) => {
      useStoreHandlers();
      server.use(
        getListExpertsMockHandler([hiredMaria]),
        http.post("*/api/experts/:id/workflows", () =>
          HttpResponse.json({ detail }, { status }),
        ),
      );
      renderAgentPage();
      await userEvent.click(
        await screen.findByRole("button", { name: "Install on Expert…" }),
      );
      await userEvent.click(
        await screen.findByRole("button", { name: "Install" }),
      );

      expect(await screen.findByText(title)).toBeDefined();
      if (says) expect(screen.getByText(says)).toBeDefined();
      expect(screen.queryByText(/try again/i)).toBeNull();
      expect(screen.queryByText(detail)).toBeNull();
    },
  );

  test("hides the action when the user has no hired experts", async () => {
    let expertsRequested = false;
    useStoreHandlers();
    server.use(
      getListExpertsMockHandler(() => {
        expertsRequested = true;
        return [];
      }),
    );

    renderAgentPage();

    await screen.findByTestId("agent-title");
    await waitFor(() => expect(expertsRequested).toBe(true));
    expect(
      screen.queryByRole("button", { name: "Install on Expert…" }),
    ).toBeNull();
  });

  test("hides the action for signed-out visitors without fetching experts", async () => {
    let expertsRequested = false;
    mockUseAuth.mockReturnValue({ user: null, isLoggedIn: false });
    useStoreHandlers();
    server.use(
      getListExpertsMockHandler(() => {
        expertsRequested = true;
        return [hiredMaria];
      }),
    );

    renderAgentPage();

    await screen.findByTestId("agent-title");
    expect(
      screen.queryByRole("button", { name: "Install on Expert…" }),
    ).toBeNull();
    expect(expertsRequested).toBe(false);
  });
});
