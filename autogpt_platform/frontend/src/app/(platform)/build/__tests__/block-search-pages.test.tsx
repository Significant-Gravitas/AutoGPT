import type { BlockInfo } from "@/app/api/__generated__/models/blockInfo";
import type { SearchResponse } from "@/app/api/__generated__/models/searchResponse";
import { getGetV2GetSpecificBlocksMockHandler200 } from "@/app/api/__generated__/endpoints/default/default.msw";
import { getGetV1ListUserGraphsMockHandler200 } from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import OnboardingProvider from "@/providers/onboarding/onboarding-provider";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { setTabIntroSeen } from "../../components/TabIntroCard/helpers";
import BuilderPage from "../page";
import { useBlockMenuStore } from "../stores/blockMenuStore";
import { useControlPanelStore } from "../stores/controlPanelStore";
import { useEdgeStore } from "../stores/edgeStore";
import { useGraphStore } from "../stores/graphStore";
import { useHistoryStore } from "../stores/historyStore";
import { useNodeStore } from "../stores/nodeStore";

const USER_ID = "user-1";
const QUERY = "number input";
const PAGE_SIZE = 8;
const TOTAL_PAGES = 4;

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-1", email: "builder@example.com" },
    isUserLoading: false,
    isLoggedIn: true,
  }),
}));

// The websocket only reports run progress, which these tests don't follow;
// a stand-in keeps the real client from opening one.
vi.mock("@/lib/autogpt-server-api/context", () => {
  const api = {
    connectWebSocket: () => Promise.resolve(),
    disconnectWebSocket: () => undefined,
    onWebSocketMessage: () => () => undefined,
    onWebSocketConnect: () => () => undefined,
    onWebSocketDisconnect: () => () => undefined,
    subscribeToGraphExecution: () => Promise.resolve(),
  };
  return {
    BackendAPIProvider: ({ children }: { children: unknown }) => children,
    useBackendAPI: () => api,
  };
});

// IndexedDB does not exist in happy-dom; drafts live in memory instead.
vi.mock("@/lib/dexie/db", () => ({
  DRAFT_EXPIRY_MS: 24 * 60 * 60 * 1000,
  db: {
    drafts: {
      put: async () => undefined,
      get: async () => undefined,
      delete: async () => undefined,
    },
  },
  cleanupExpiredDrafts: async () => 0,
}));

// happy-dom lays nothing out and its IntersectionObserver never reports, so
// this one reports what a browser would for the end-of-list loader: whether
// it shows in the panel's scroll area, once when observing starts and again
// whenever that changes.
class ScrollAreaObserver {
  static loaderShown = false;
  static live = new Set<ScrollAreaObserver>();

  private targets: Element[] = [];

  constructor(private callback: IntersectionObserverCallback) {}

  observe(target: Element) {
    this.targets.push(target);
    ScrollAreaObserver.live.add(this);
    setTimeout(() => this.report(), 0);
  }

  unobserve(target: Element) {
    this.targets = this.targets.filter((observed) => observed !== target);
  }

  disconnect() {
    this.targets = [];
    ScrollAreaObserver.live.delete(this);
  }

  takeRecords() {
    return [];
  }

  report() {
    if (!ScrollAreaObserver.live.has(this) || this.targets.length === 0) return;
    const isIntersecting = ScrollAreaObserver.loaderShown;
    this.callback(
      this.targets.map(
        (target) =>
          ({
            target,
            isIntersecting,
            intersectionRatio: isIntersecting ? 1 : 0,
          }) as IntersectionObserverEntry,
      ),
      this as unknown as IntersectionObserver,
    );
  }

  static setLoaderShown(shown: boolean) {
    ScrollAreaObserver.loaderShown = shown;
    for (const observer of ScrollAreaObserver.live) observer.report();
  }
}

function block(page: number, index: number): BlockInfo {
  return {
    id: `block-${page}-${index}`,
    name: `Number Input ${page}.${index}`,
    description: "Takes a number.",
    inputSchema: { type: "object", properties: {} },
    outputSchema: { type: "object", properties: {} },
    costs: [],
    categories: [],
    contributors: [],
    staticOutput: false,
    uiType: "Standard",
  };
}

interface SearchRequest {
  page: number;
  searchID: string | null;
}

let searches: SearchRequest[];

// Answers the typed query with TOTAL_PAGES pages of PAGE_SIZE blocks, as the
// backend does: every answer names the search's history entry.
function mockSearch() {
  server.use(
    http.get("/api/proxy/api/builder/search", ({ request }) => {
      const url = new URL(request.url);
      if (url.searchParams.get("search_query") !== QUERY) {
        return HttpResponse.json(
          { detail: "unexpected query" },
          { status: 400 },
        );
      }
      const page = Number(url.searchParams.get("page"));
      searches.push({ page, searchID: url.searchParams.get("search_id") });
      const response: SearchResponse = {
        items: Array.from({ length: PAGE_SIZE }, (_, index) =>
          block(page, index),
        ),
        search_id: "search-1",
        total_items: {
          blocks: PAGE_SIZE * TOTAL_PAGES,
          integrations: 0,
          marketplace_agents: 0,
          my_agents: 0,
        },
        pagination: {
          total_items: PAGE_SIZE * TOTAL_PAGES,
          total_pages: TOTAL_PAGES,
          current_page: page,
          page_size: PAGE_SIZE,
        },
      };
      return HttpResponse.json(response);
    }),
    getGetV2GetSpecificBlocksMockHandler200([]),
    getGetV1ListUserGraphsMockHandler200([]),
  );
}

beforeEach(() => {
  searches = [];
  ScrollAreaObserver.loaderShown = false;
  ScrollAreaObserver.live.clear();
  vi.stubGlobal("IntersectionObserver", ScrollAreaObserver);
  setTabIntroSeen("build", USER_ID);
  mockSearch();
});

afterEach(() => {
  vi.unstubAllGlobals();
  useBlockMenuStore.getState().reset();
  useControlPanelStore.getState().reset();
  useNodeStore.getState().setNodes([]);
  useNodeStore.getState().setNodeCounter(0);
  useEdgeStore.getState().setEdges([]);
  useGraphStore.getState().reset();
  useHistoryStore.getState().clear();
});

function renderBuilder() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  render(
    <QueryClientProvider client={queryClient}>
      <NuqsTestingAdapter searchParams="" hasMemory>
        <OnboardingProvider>
          <TooltipProvider>
            <BuilderPage />
            <Toaster />
          </TooltipProvider>
        </OnboardingProvider>
      </NuqsTestingAdapter>
    </QueryClientProvider>,
  );
  return queryClient;
}

function searchedPages() {
  return searches.map((search) => search.page);
}

function shownRows() {
  return document.querySelectorAll('[data-id^="block-card-"]').length;
}

// Long enough for a loader that would load on its own to have asked for the
// next page: the list asks as soon as it has rendered a page.
async function letTheListSettle(queryClient: QueryClient) {
  await act(() => new Promise((resolve) => setTimeout(resolve, 500)));
  expect(
    queryClient.isFetching({ queryKey: ["/api/builder/search"] }),
    "the search should have settled",
  ).toBe(0);
}

test("a block search loads only its first page until the list is scrolled to its end, then one more", async () => {
  const user = userEvent.setup();
  const queryClient = renderBuilder();

  await user.click(await screen.findByTestId("blocks-control-blocks-button"));
  await user.type(
    await screen.findByPlaceholderText(
      "Blocks, Workflows, Integrations or Keywords...",
    ),
    QUERY,
  );

  await waitFor(() => expect(shownRows()).toBeGreaterThan(0));
  await letTheListSettle(queryClient);
  expect(searchedPages(), "typing a search should load one page").toEqual([1]);
  expect(shownRows()).toBe(PAGE_SIZE);

  act(() => ScrollAreaObserver.setLoaderShown(true));
  // The next page's rows push the loader back below the panel's scroll area.
  ScrollAreaObserver.loaderShown = false;
  await waitFor(() => expect(shownRows()).toBe(2 * PAGE_SIZE));
  await letTheListSettle(queryClient);
  expect(
    searchedPages(),
    "scrolling to the end should load the next page",
  ).toEqual([1, 2]);
  expect(shownRows()).toBe(2 * PAGE_SIZE);
  expect(searches.at(-1)?.searchID).toBe("search-1");
});
