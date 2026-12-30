import { getGetV2ListLibraryFoldersMockHandler } from "@/app/api/__generated__/endpoints/folders/folders.msw";
import { getGetV1ListAllExecutionsMockHandler } from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import {
  getGetV2ListFavoriteLibraryAgentsMockHandler,
  getGetV2ListLibraryAgentsMockHandler,
  getGetV2ListLibraryAgentsResponseMock,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import { server } from "@/mocks/mock-server";
import {
  ORG_HEADER_NAME,
  TEAM_HEADER_NAME,
} from "@/services/org-team/header-names";
import { useOrgTeamStore } from "@/services/org-team/store";
import { act, render, screen, waitFor } from "@/tests/integrations/test-utils";
import { describe, expect, test } from "vitest";
import LibraryPage from "../page";

const PERSONAL_ORG = {
  id: "org-personal",
  name: "Personal",
  slug: "personal",
  avatarUrl: null,
  isPersonal: true,
  memberCount: 1,
};
const DEFAULT_TEAM = {
  id: "team-default",
  name: "Default",
  slug: "default",
  isDefault: true,
  joinPolicy: "OPEN",
  orgId: PERSONAL_ORG.id,
};

function page<T>(items: T[], pageSize: number) {
  return {
    total_items: items.length,
    total_pages: 1,
    current_page: 1,
    page_size: pageSize,
  };
}

// Each favorites request, by the workspace it was sent for.
function recordFavoritesRequests() {
  const asked: { org: string | null; team: string | null }[] = [];
  const favorites = ["Morning Digest", "Invoice Sorter"].map((name, n) => ({
    ...getGetV2ListLibraryAgentsResponseMock().agents[0],
    id: `fav-${n}`,
    name,
    is_favorite: true,
  }));
  server.use(
    getGetV2ListLibraryAgentsMockHandler({
      agents: [],
      pagination: page([], 20),
    }),
    getGetV2ListFavoriteLibraryAgentsMockHandler(({ request }) => {
      asked.push({
        org: request.headers.get(ORG_HEADER_NAME),
        team: request.headers.get(TEAM_HEADER_NAME),
      });
      return { agents: favorites, pagination: page(favorites, 10) };
    }),
    getGetV2ListLibraryFoldersMockHandler({
      folders: [],
      pagination: page([], 20),
    }),
    getGetV1ListAllExecutionsMockHandler([]),
  );
  return asked;
}

function favoritesTab() {
  return screen
    .getAllByRole("tab")
    .find((tab) => tab.textContent?.match(/favorites/i));
}

describe("LibraryPage favorites before the workspace opens", () => {
  test("asks for the favorites once, in the workspace, once it has opened", async () => {
    const asked = recordFavoritesRequests();
    // A page load: the page renders before the workspace opens.
    useOrgTeamStore.setState({
      activeOrgID: null,
      activeTeamID: null,
      orgs: [],
      teams: [],
      isLoaded: false,
    });

    render(<LibraryPage />);
    await waitFor(() => expect(favoritesTab()).toBeDefined());
    expect(asked).toEqual([]);

    act(() => {
      useOrgTeamStore.getState().setPersonalScope(PERSONAL_ORG, DEFAULT_TEAM);
    });

    await waitFor(() =>
      expect(favoritesTab()?.textContent).toContain("Favorites 2"),
    );
    expect(asked).toEqual([{ org: PERSONAL_ORG.id, team: DEFAULT_TEAM.id }]);
  });
});
