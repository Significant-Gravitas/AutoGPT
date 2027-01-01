import { QueryClient } from "@tanstack/react-query";
import { describe, expect, test, vi } from "vitest";
import { settled } from "@/app/(platform)/teams/__tests__/settled";
import { LibraryAgentSort } from "@/app/api/__generated__/models/libraryAgentSort";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { server } from "@/mocks/mock-server";
import {
  getGetV2ListLibraryAgentsMockHandler,
  getGetV2ListLibraryAgentsResponseMock,
  getGetV2ListFavoriteLibraryAgentsMockHandler,
  getGetV2ListFavoriteLibraryAgentsResponseMock,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import {
  getGetV2ListLibraryFoldersMockHandler,
  getGetV2ListLibraryFoldersResponseMock,
} from "@/app/api/__generated__/endpoints/folders/folders.msw";
import { getGetV1ListAllExecutionsMockHandler } from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { LibraryAgentList } from "../components/LibraryAgentList/LibraryAgentList";
import { FavoriteAnimationProvider } from "../context/FavoriteAnimationContext";
import { COMPANY_WIDE_TAB } from "../types";

vi.mock("@/services/feature-flags/use-get-flag", async () => {
  const actual = await vi.importActual<
    typeof import("@/services/feature-flags/use-get-flag")
  >("@/services/feature-flags/use-get-flag");
  return {
    ...actual,
    useGetFlag: () => false,
  };
});

function makeAgent(overrides: Partial<LibraryAgent>): LibraryAgent {
  const base = getGetV2ListLibraryAgentsResponseMock().agents[0];
  return {
    ...base,
    has_external_trigger: false,
    is_scheduled: false,
    recommended_schedule_cron: null,
    next_scheduled_run: null,
    ...overrides,
  };
}

function setupHandlers(agents: LibraryAgent[], favorites: LibraryAgent[] = []) {
  server.use(
    getGetV2ListLibraryAgentsMockHandler({
      ...getGetV2ListLibraryAgentsResponseMock(),
      agents,
      pagination: {
        total_items: agents.length,
        total_pages: 1,
        current_page: 1,
        page_size: 20,
      },
    }),
    getGetV2ListFavoriteLibraryAgentsMockHandler({
      ...getGetV2ListFavoriteLibraryAgentsResponseMock(),
      agents: favorites,
      pagination: {
        total_items: favorites.length,
        total_pages: 1,
        current_page: 1,
        page_size: 10,
      },
    }),
    getGetV2ListLibraryFoldersMockHandler(
      getGetV2ListLibraryFoldersResponseMock({
        folders: [],
        pagination: {
          total_items: 0,
          total_pages: 1,
          current_page: 1,
          page_size: 20,
        },
      }),
    ),
    getGetV1ListAllExecutionsMockHandler([]),
  );
}

type Tab = "all" | "favorites" | typeof COMPANY_WIDE_TAB;

function renderList(
  statusFilter: "all" | "scheduled" | "idle",
  activeTab: Tab = "all",
) {
  const queryClient = new QueryClient();
  const { rerender } = render(listOn(statusFilter, activeTab), { queryClient });
  return {
    queryClient,
    openTab: (tab: Tab) => rerender(listOn(statusFilter, tab)),
  };
}

function listOn(statusFilter: "all" | "scheduled" | "idle", activeTab: Tab) {
  return (
    <FavoriteAnimationProvider onAnimationComplete={() => undefined}>
      <LibraryAgentList
        searchTerm=""
        librarySort={LibraryAgentSort.createdAt}
        setLibrarySort={() => undefined}
        selectedFolderId={null}
        onFolderSelect={() => undefined}
        tabs={[]}
        activeTab={activeTab}
        onTabChange={() => undefined}
        statusFilter={statusFilter}
        onStatusFilterChange={() => undefined}
      />
    </FavoriteAnimationProvider>
  );
}

/** The list a page at a time: All's pages, and the company's own. Gives back
 *  the pages of All that were asked for. */
function servePages(all: LibraryAgent[][], company: LibraryAgent[][]) {
  const asked: number[] = [];
  setupHandlers([]);
  server.use(
    getGetV2ListLibraryAgentsMockHandler(({ request }) => {
      const params = new URL(request.url).searchParams;
      const isCompany = params.get("company_wide") === "true";
      const pages = isCompany ? company : all;
      const page = Number(params.get("page") ?? 1);
      if (!isCompany) asked.push(page);
      return {
        agents: pages[page - 1],
        pagination: {
          total_items: pages.flat().length,
          total_pages: pages.length,
          current_page: page,
          page_size: 1,
        },
      };
    }),
  );
  return asked;
}

function numbered(name: string, isScheduled = false) {
  return makeAgent({
    id: `a-${name}`,
    graph_id: `g-${name}`,
    name,
    is_scheduled: isScheduled,
  });
}

describe("LibraryAgentList — Scheduled status filter", () => {
  test("includes agents with is_scheduled=true even when recommended_schedule_cron is null", async () => {
    setupHandlers([
      makeAgent({
        id: "a-actually-scheduled",
        graph_id: "g-actually-scheduled",
        name: "Actually Scheduled Agent",
        is_scheduled: true,
        recommended_schedule_cron: null,
      }),
      makeAgent({
        id: "a-idle",
        graph_id: "g-idle",
        name: "Idle Agent",
      }),
    ]);

    renderList("scheduled");

    expect(await screen.findByText("Actually Scheduled Agent")).toBeDefined();
    await waitFor(() => {
      expect(screen.queryByText("Idle Agent")).toBeNull();
    });
  });

  test("excludes agents that only have recommended_schedule_cron (not actually scheduled by the user) from the scheduled filter", async () => {
    setupHandlers([
      makeAgent({
        id: "a-recommendation-only",
        graph_id: "g-recommendation-only",
        name: "Recommendation Only Agent",
        is_scheduled: false,
        recommended_schedule_cron: "0 9 * * *",
      }),
    ]);

    renderList("scheduled");

    await waitFor(() => {
      expect(screen.queryByText("Recommendation Only Agent")).toBeNull();
    });
  });

  test("includes agents that only have recommended_schedule_cron in the idle filter", async () => {
    setupHandlers([
      makeAgent({
        id: "a-recommendation-only",
        graph_id: "g-recommendation-only",
        name: "Recommendation Only Agent",
        is_scheduled: false,
        recommended_schedule_cron: "0 9 * * *",
      }),
    ]);

    renderList("idle");

    expect(await screen.findByText("Recommendation Only Agent")).toBeDefined();
  });

  test("excludes idle agents (no schedule, no recommendation) from the scheduled filter", async () => {
    setupHandlers([
      makeAgent({
        id: "a-idle",
        graph_id: "g-idle",
        name: "Idle Agent",
      }),
    ]);

    renderList("scheduled");

    // List should render (no loading spinner stuck) — wait briefly for the
    // empty filtered state to settle.
    await waitFor(() => {
      expect(screen.queryByText("Idle Agent")).toBeNull();
    });
  });

  test("excludes agents with is_scheduled=true from the idle filter", async () => {
    setupHandlers([
      makeAgent({
        id: "a-actually-scheduled",
        graph_id: "g-actually-scheduled",
        name: "Actually Scheduled Agent",
        is_scheduled: true,
        recommended_schedule_cron: null,
      }),
      makeAgent({
        id: "a-idle",
        graph_id: "g-idle",
        name: "Idle Agent",
      }),
    ]);

    renderList("idle");

    expect(await screen.findByText("Idle Agent")).toBeDefined();
    await waitFor(() => {
      expect(screen.queryByText("Actually Scheduled Agent")).toBeNull();
    });
  });

  test("leaves a workflow whose schedule is unknown out of the idle filter", async () => {
    setupHandlers([
      makeAgent({
        id: "a-unknown",
        graph_id: "g-unknown",
        name: "Maybe Scheduled Agent",
        schedule_info_unavailable: true,
      }),
      makeAgent({ id: "a-idle", graph_id: "g-idle", name: "Idle Agent" }),
    ]);

    renderList("idle");

    expect(await screen.findByText("Idle Agent")).toBeDefined();
    await waitFor(() => {
      expect(screen.queryByText("Maybe Scheduled Agent")).toBeNull();
    });
  });

  test("a filter that matches no favorites doesn't say there are none", async () => {
    const favorite = makeAgent({
      id: "a-unknown",
      graph_id: "g-unknown",
      name: "Maybe Scheduled Agent",
      is_favorite: true,
      schedule_info_unavailable: true,
    });
    setupHandlers([favorite], [favorite]);

    renderList("scheduled", "favorites");

    expect(
      await screen.findByText(/Schedules are temporarily unavailable/),
    ).toBeDefined();
    expect(screen.queryByText("No favorite workflows yet")).toBeNull();
  });

  test("reads on in Company-wide after All's pages held no match", async () => {
    const asked = servePages(
      ["One", "Two", "Three", "Four"].map((name) => [numbered(name)]),
      [[numbered("Five")], [numbered("Weekly update", true)]],
    );
    const { openTab, queryClient } = renderList("scheduled");
    // It gives up on All after three pages without one.
    await waitFor(() => expect(asked).toEqual([1, 2, 3]));
    await settled(queryClient);

    openTab(COMPANY_WIDE_TAB);
    expect(await screen.findByText("Weekly update")).toBeDefined();
  });

  test("counts what All holds, whichever tab is open", async () => {
    servePages(
      [[numbered("One", true), numbered("Two", true), numbered("Three")]],
      [[numbered("Weekly update", true)]],
    );
    const { openTab } = renderList("scheduled");
    expect(await screen.findByText("One")).toBeDefined();
    expect(screen.getByTestId("agents-count").textContent).toBe("2");

    openTab(COMPANY_WIDE_TAB);
    expect(await screen.findByText("Weekly update")).toBeDefined();
    expect(screen.getByTestId("agents-count").textContent).toBe("2");
  });
});
