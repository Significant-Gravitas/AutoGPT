import {
  getGetV2ListFavoriteLibraryAgentsQueryKey,
  getGetV2ListLibraryAgentsQueryKey,
  type getV2ListLibraryAgentsResponse,
} from "@/app/api/__generated__/endpoints/library/library";
import { getGetV2GetLibraryAgentResponseMock } from "@/app/api/__generated__/endpoints/library/library.msw";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { type InfiniteData, QueryClient } from "@tanstack/react-query";
import { describe, expect, test } from "vitest";
import { forgetWorkflow } from "./forget-workflow";

function workflow(id: string) {
  return getGetV2GetLibraryAgentResponseMock({ id });
}

describe("forgetWorkflow", () => {
  const deleted = workflow("deleted");
  const other = workflow("other");
  const third = workflow("third");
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
    const favorites = getGetV2ListFavoriteLibraryAgentsQueryKey({ page: 1 });
    queryClient.setQueryData(long, {
      pageParams: [1, 2],
      pages: [page([other], 12), page([deleted, third], 12)],
    });
    queryClient.setQueryData(listKey(), page([deleted, other], 2));
    queryClient.setQueryData(favorites, {
      pageParams: [1],
      pages: [page([deleted], 1)],
    });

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
      queryClient
        .getQueryData<InfiniteData<getV2ListLibraryAgentsResponse>>(favorites)
        ?.pages.map(read),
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
