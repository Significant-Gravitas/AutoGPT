import {
  getGetV2GetSpecificAgentMockHandler,
  getGetV2GetSpecificAgentResponseMock,
  getGetV2ListStoreAgentsMockHandler,
  getGetV2ListStoreAgentsResponseMock,
} from "@/app/api/__generated__/endpoints/store/store.msw";
import {
  getGetV2GetAgentByStoreIdMockHandler,
  getPostV2AddMarketplaceAgentMockHandler,
  getPostV2AddMarketplaceAgentResponseMock,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { http, HttpResponse } from "msw";
import {
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { MainAgentPage } from "../MainAgentPage";

const { mockPush, mockToast, mockUseAuth } = vi.hoisted(() => ({
  mockPush: vi.fn(),
  mockToast: vi.fn(),
  mockUseAuth: vi.fn(),
}));

vi.mock("next/navigation", () => ({
  useRouter: () => ({
    push: mockPush,
    replace: vi.fn(),
    prefetch: vi.fn(),
    back: vi.fn(),
    forward: vi.fn(),
    refresh: vi.fn(),
  }),
  usePathname: () => "/marketplace/agent/autogpt/listed-agent",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: mockUseAuth,
}));

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  useToast: () => ({ toast: mockToast }),
  useToastOnFail: () => vi.fn(),
  toast: mockToast,
}));

beforeEach(() => {
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "false");
  mockUseAuth.mockReturnValue({
    user: { id: "user-1" },
    isLoggedIn: true,
    isUserLoading: false,
  });
  useOrgTeamStore.setState({
    activeOrgID: "org-personal",
    activeTeamID: "team-default",
    orgs: [],
    teams: [
      {
        id: "team-default",
        name: "General",
        slug: "general",
        isDefault: true,
        joinPolicy: "OPEN",
        orgId: "org-personal",
      },
    ],
    isLoaded: true,
  });
});

afterEach(() => {
  vi.unstubAllEnvs();
  mockPush.mockReset();
  mockToast.mockReset();
});

// The listing shows before its Library lookup answers, with Add held off
// until then: a click before it would be lost.
async function addOnceTheLibraryHasAnswered() {
  const add = await screen.findByRole("button", { name: "Add to library" });
  await waitFor(() => expect(add.hasAttribute("disabled")).toBe(false));
  return add;
}

test("without organizations, Add to library adds the listed version and opens it in the Library", async () => {
  const addRequests: unknown[] = [];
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
    getGetV2GetAgentByStoreIdMockHandler(null),
    getPostV2AddMarketplaceAgentMockHandler(async ({ request }) => {
      addRequests.push(await request.json());
      return {
        ...getPostV2AddMarketplaceAgentResponseMock(),
        id: "library-agent-1",
        graph_id: "graph-1",
        organization_id: "org-personal",
        team_id: "team-default",
      };
    }),
  );

  render(
    <MainAgentPage params={{ creator: "autogpt", slug: "listed-agent" }} />,
  );

  fireEvent.click(await addOnceTheLibraryHasAnswered());

  await waitFor(() =>
    expect(mockPush).toHaveBeenCalledWith(
      "/library/agents/library-agent-1?organizationId=org-personal&teamId=team-default",
    ),
  );
  expect(addRequests).toEqual([{ store_listing_version_id: "listing-1" }]);
  expect(mockToast).toHaveBeenCalledWith(
    expect.objectContaining({ description: "Redirecting to your library..." }),
  );
  // While the page navigates away, the button can't send a second add.
  await waitFor(() =>
    expect(
      screen.getByTestId("agent-add-library-button").hasAttribute("disabled"),
    ).toBe(true),
  );
  // No workspace picker: with a team in the store, the picker would be named
  // after the team or the org.
  expect(
    screen.queryByRole("button", { name: "Choose where to add Listed Agent" }),
  ).toBeNull();
  expect(
    screen.queryByRole("button", { name: /^Add Listed Agent to / }),
  ).toBeNull();
});

test("without organizations, a workflow already in the Library shows See runs and opens it", async () => {
  const addRequests: unknown[] = [];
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
    getGetV2GetAgentByStoreIdMockHandler({
      ...getPostV2AddMarketplaceAgentResponseMock(),
      id: "library-agent-1",
      graph_id: "graph-1",
      organization_id: "org-personal",
      team_id: "team-default",
    }),
    getPostV2AddMarketplaceAgentMockHandler(async ({ request }) => {
      addRequests.push(await request.json());
      return getPostV2AddMarketplaceAgentResponseMock();
    }),
  );

  render(
    <MainAgentPage params={{ creator: "autogpt", slug: "listed-agent" }} />,
  );

  fireEvent.click(await screen.findByRole("button", { name: "See runs" }));

  await waitFor(() =>
    expect(mockPush).toHaveBeenCalledWith(
      "/library/agents/library-agent-1?organizationId=org-personal&teamId=team-default",
    ),
  );
  expect(addRequests).toEqual([]);
  expect(screen.queryByRole("button", { name: "Add to library" })).toBeNull();
  expect(
    screen.queryByRole("button", { name: "Choose where to add Listed Agent" }),
  ).toBeNull();
});

test("without organizations, a failed add shows an error and stays on the listing", async () => {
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
    getGetV2GetAgentByStoreIdMockHandler(null),
    http.post("/api/proxy/api/library/agents", () =>
      HttpResponse.json({ detail: "Something went wrong" }, { status: 500 }),
    ),
  );

  render(
    <MainAgentPage params={{ creator: "autogpt", slug: "listed-agent" }} />,
  );

  fireEvent.click(await addOnceTheLibraryHasAnswered());

  await waitFor(() =>
    expect(mockToast).toHaveBeenCalledWith(
      expect.objectContaining({ variant: "destructive" }),
    ),
  );
  expect(mockPush).not.toHaveBeenCalled();
  const addAgain = await screen.findByRole("button", {
    name: "Add to library",
  });
  await waitFor(() => expect(addAgain.hasAttribute("disabled")).toBe(false));
});
