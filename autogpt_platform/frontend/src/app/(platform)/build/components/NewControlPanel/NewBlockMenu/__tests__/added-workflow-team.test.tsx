import {
  getGetV2GetLibraryAgentMockHandler,
  getPostV2AddMarketplaceAgentMockHandler,
  getPostV2AddMarketplaceAgentResponseMock,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import {
  getGetV2GetSpecificAgentMockHandler,
  getGetV2ListStoreAgentsMockHandler,
  getGetV2ListStoreAgentsResponseMock,
} from "@/app/api/__generated__/endpoints/store/store.msw";
import type { GraphModel } from "@/app/api/__generated__/models/graphModel";
import { setLastUsedTeam } from "@/components/contextual/TeamPicker/helpers";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { useGraphStore } from "../../../../stores/graphStore";
import { MarketplaceAgentsContent } from "../MarketplaceAgentsContent/MarketplaceAgentsContent";

vi.mock("../hooks/useAddAgentToBuilder", () => ({
  useAddAgentToBuilder: () => ({
    addAgentToBuilder: vi.fn(),
    addLibraryAgentToBuilder: vi.fn(),
  }),
}));

function team(id: string, name: string) {
  return {
    id,
    name,
    slug: id,
    isDefault: name === "General",
    joinPolicy: "OPEN",
    orgId: "org-1",
  };
}

let sent: (string | null)[];

beforeEach(() => {
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
  window.localStorage.clear();
  sent = [];
  useOrgTeamStore.setState({
    activeOrgID: "org-1",
    activeTeamID: null,
    isOrgOpen: true,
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
    teams: [team("team-general", "General"), team("team-design", "Design")],
    isLoaded: true,
  });
  const [agent] = getGetV2ListStoreAgentsResponseMock().agents;
  server.use(
    getGetV2ListStoreAgentsMockHandler({
      agents: [{ ...agent, agent_name: "News reader", agent_image: "" }],
      pagination: {
        current_page: 1,
        total_pages: 1,
        total_items: 1,
        page_size: 10,
      },
    }),
    getGetV2GetSpecificAgentMockHandler(),
    getGetV2GetLibraryAgentMockHandler(),
    getPostV2AddMarketplaceAgentMockHandler(({ request }) => {
      sent.push(request.headers.get("X-Team-Id"));
      return getPostV2AddMarketplaceAgentResponseMock();
    }),
  );
});

afterEach(() => {
  vi.unstubAllEnvs();
  useGraphStore.setState({ loadedGraph: null });
});

async function addFromMarketplace(searchParams = "") {
  render(
    <NuqsTestingAdapter searchParams={searchParams}>
      <MarketplaceAgentsContent />
      <Toaster />
    </NuqsTestingAdapter>,
  );
  await userEvent.click(await screen.findByText("News reader"));
}

it.each([
  { picked: null, goesTo: "team-general" },
  { picked: "team-design", goesTo: "team-design" },
])(
  "adds to $goesTo for a new workflow when $picked was picked",
  async ({ picked, goesTo }) => {
    if (picked) setLastUsedTeam("org-1", picked);
    await addFromMarketplace();
    await waitFor(() => expect(sent).toEqual([goesTo]));
  },
);

it.each([
  { place: "a team", teamId: "team-design" },
  { place: "the organization's own place", teamId: null },
])("adds where a saved workflow is: $place", async ({ teamId }) => {
  setLastUsedTeam("org-1", "team-general");
  // The app works in one team, which says nothing about the workflow's place.
  useOrgTeamStore.setState({ activeTeamID: "team-general" });
  useGraphStore.setState({
    loadedGraph: { id: "graph-1", team_id: teamId } as GraphModel,
  });
  await addFromMarketplace("?flowID=graph-1");
  await waitFor(() => expect(sent).toEqual([teamId]));
});

it("adds nothing while the teams can't be loaded, and asks for them again", async () => {
  useOrgTeamStore.setState({ teams: [] });
  await addFromMarketplace();

  expect(await screen.findByText("We couldn't load your teams.")).toBeDefined();
  expect(sent).toEqual([]);
  expect(useOrgTeamStore.getState().teamRetries).toBe(1);
});
