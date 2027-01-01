import { describe, expect, test } from "vitest";
import { InfiniteData, QueryClient } from "@tanstack/react-query";

import {
  getGetV2ListFavoriteLibraryAgentsQueryKey,
  getGetV2ListLibraryAgentsQueryKey,
  getV2ListFavoriteLibraryAgentsResponse,
  type getV2ListLibraryAgentsResponse,
} from "@/app/api/__generated__/endpoints/library/library";
import { getGetV2ListLibraryAgentsResponseMock } from "@/app/api/__generated__/endpoints/library/library.msw";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { forgetWorkflow, updateFavoriteInQueries } from "../helpers";

type FavoritesData = InfiniteData<
  getV2ListFavoriteLibraryAgentsResponse,
  number | undefined
>;

function makeAgent(overrides: Partial<LibraryAgent>): LibraryAgent {
  return { ...getGetV2ListLibraryAgentsResponseMock().agents[0], ...overrides };
}

function favoritesData(agents: LibraryAgent[]): FavoritesData {
  return {
    pageParams: [1],
    pages: [
      {
        status: 200,
        headers: new Headers(),
        data: {
          agents,
          pagination: {
            total_items: agents.length,
            total_pages: 1,
            current_page: 1,
            page_size: 10,
          },
        },
      },
    ],
  };
}

function agentIds(data: FavoritesData | undefined) {
  const page = data?.pages[0];
  return page?.status === 200 ? page.data.agents.map((a) => a.id) : [];
}

const unsearchedKey = getGetV2ListFavoriteLibraryAgentsQueryKey({
  page: 1,
  page_size: 10,
});
const searchedKey = getGetV2ListFavoriteLibraryAgentsQueryKey({
  page: 1,
  page_size: 10,
  search_term: "invoice",
});

function setup() {
  const queryClient = new QueryClient();
  const existing = makeAgent({ id: "invoice-bot", name: "Invoice Bot" });
  queryClient.setQueryData(unsearchedKey, favoritesData([existing]));
  queryClient.setQueryData(searchedKey, favoritesData([existing]));
  return { queryClient, existing };
}

describe("updateFavoriteInQueries", () => {
  test("adding a favorite leaves searched favorites lists to the server", () => {
    const { queryClient } = setup();
    const added = makeAgent({ id: "weather-bot", name: "Weather Bot" });

    updateFavoriteInQueries({
      queryClient,
      agentId: added.id,
      agent: added,
      newIsFavorite: true,
    });

    expect(
      agentIds(queryClient.getQueryData<FavoritesData>(unsearchedKey)),
    ).toEqual(["weather-bot", "invoice-bot"]);
    expect(
      agentIds(queryClient.getQueryData<FavoritesData>(searchedKey)),
    ).toEqual(["invoice-bot"]);
  });

  test("removing a favorite drops it from every favorites list", () => {
    const { queryClient, existing } = setup();

    updateFavoriteInQueries({
      queryClient,
      agentId: existing.id,
      agent: existing,
      newIsFavorite: false,
    });

    expect(
      agentIds(queryClient.getQueryData<FavoritesData>(unsearchedKey)),
    ).toEqual([]);
    expect(
      agentIds(queryClient.getQueryData<FavoritesData>(searchedKey)),
    ).toEqual([]);
  });

  test("removing a favorite lowers the total on every loaded page", () => {
    const queryClient = new QueryClient();
    const removed = makeAgent({ id: "fav-1" });
    const pageOf = (page: number, agents: LibraryAgent[]) => ({
      status: 200 as const,
      headers: new Headers(),
      data: {
        agents,
        pagination: {
          total_items: 25,
          total_pages: 3,
          current_page: page,
          page_size: 10,
        },
      },
    });
    queryClient.setQueryData<FavoritesData>(unsearchedKey, {
      pageParams: [1, 2],
      pages: [pageOf(1, [removed]), pageOf(2, [makeAgent({ id: "fav-11" })])],
    });

    updateFavoriteInQueries({
      queryClient,
      agentId: removed.id,
      agent: removed,
      newIsFavorite: false,
    });

    const data = queryClient.getQueryData<FavoritesData>(unsearchedKey);
    expect(
      data?.pages.map((page) =>
        page.status === 200 ? page.data.pagination.total_items : null,
      ),
    ).toEqual([24, 24]);
  });
});

describe("forgetWorkflow", () => {
  const deleted = makeAgent({ id: "deleted" });
  const other = makeAgent({ id: "other" });
  const third = makeAgent({ id: "third" });
  const listKey = getGetV2ListLibraryAgentsQueryKey;

  function page(
    agents: LibraryAgent[],
    total_items: number,
  ): getV2ListLibraryAgentsResponse {
    return {
      status: 200,
      headers: new Headers(),
      data: {
        agents,
        pagination: {
          total_items,
          total_pages: 2,
          current_page: 1,
          page_size: 10,
        },
      },
    };
  }

  function read(response: getV2ListLibraryAgentsResponse) {
    if (response.status !== 200) return null;
    const { agents, pagination } = response.data;
    return [agents.map(({ id }) => id), pagination.total_items];
  }

  test("takes it off every list it was in, and off the total on each loaded page", () => {
    const queryClient = new QueryClient();
    const long = listKey({ page: 1 });
    queryClient.setQueryData(long, {
      pageParams: [1, 2],
      pages: [page([other], 12), page([deleted, third], 12)],
    });
    queryClient.setQueryData(listKey(), page([deleted, other], 2));
    queryClient.setQueryData(unsearchedKey, favoritesData([deleted]));

    forgetWorkflow(queryClient, deleted.id);

    expect(
      queryClient
        .getQueryData<InfiniteData<getV2ListLibraryAgentsResponse>>(long)
        ?.pages.map(read),
    ).toEqual([
      [["other"], 11],
      [["third"], 11],
    ]);
    expect(
      read(
        queryClient.getQueryData<getV2ListLibraryAgentsResponse>(listKey())!,
      ),
    ).toEqual([["other"], 1]);
    // The last favorite: with a total of none, Favorites says it is empty.
    expect(
      queryClient.getQueryData<FavoritesData>(unsearchedKey)?.pages.map(read),
    ).toEqual([[[], 0]]);
  });

  test("leaves the total of a list it wasn't in", () => {
    const queryClient = new QueryClient();
    const searched = listKey({ page: 1, search_term: "other" });
    const before = { pageParams: [1], pages: [page([other], 12)] };
    queryClient.setQueryData(searched, before);

    forgetWorkflow(queryClient, deleted.id);

    expect(queryClient.getQueryData(searched)).toEqual(before);
  });
});
