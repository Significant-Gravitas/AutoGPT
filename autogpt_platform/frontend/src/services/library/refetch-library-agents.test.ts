import { QueryClient, QueryObserver } from "@tanstack/react-query";
import { describe, expect, onTestFinished, test } from "vitest";
import { refetchLibraryAgentLists } from "./refetch-library-agents";

const ALL_LIST = ["/api/library/agents", { page: 1, page_size: 20 }];
const FAVORITES = ["/api/library/agents/favorites", { page: 1, page_size: 10 }];
const SEARCHED_FAVORITES = [
  "/api/library/agents/favorites",
  { page: 1, page_size: 10, search_term: "inbox" },
];

describe("refetchLibraryAgentLists", () => {
  test("reads the Library's lists and the favorites on screen again, and marks the other favorites stale", async () => {
    // Fresh until something changes them, as the app's lists are for a minute.
    // Never garbage-collected, so no timer outlives the test.
    const queryClient = new QueryClient({
      defaultOptions: { queries: { staleTime: Infinity, gcTime: Infinity } },
    });
    const reads: string[] = [];
    function read(list: string) {
      return () => {
        reads.push(list);
        return list;
      };
    }
    await queryClient.fetchQuery({ queryKey: ALL_LIST, queryFn: read("all") });
    await queryClient.fetchQuery({
      queryKey: FAVORITES,
      queryFn: read("favorites"),
    });
    await queryClient.fetchQuery({
      queryKey: SEARCHED_FAVORITES,
      queryFn: read("searched favorites"),
    });
    // The Favorites tab shows the list without a search.
    const onScreen = new QueryObserver(queryClient, {
      queryKey: FAVORITES,
      queryFn: read("favorites"),
    });
    onTestFinished(onScreen.subscribe(() => {}));
    reads.length = 0;

    await refetchLibraryAgentLists(queryClient);

    expect(reads.sort()).toEqual(["all", "favorites"]);
    expect(queryClient.getQueryState(SEARCHED_FAVORITES)?.isInvalidated).toBe(
      true,
    );
  });

  test("a favorites read sent before it, on the list's first load, isn't what the list ends with", async () => {
    const queryClient = new QueryClient({
      defaultOptions: { queries: { gcTime: Infinity } },
    });
    let releaseFirstRead: (answer: string) => void = () => {};
    let reads = 0;
    // The Favorites tab watches the list, which starts its first read.
    const favorites = new QueryObserver(queryClient, {
      queryKey: FAVORITES,
      queryFn: () => {
        reads += 1;
        if (reads > 1) return "read after the delete";
        return new Promise<string>((resolve) => {
          releaseFirstRead = resolve;
        });
      },
    });
    onTestFinished(favorites.subscribe(() => {}));
    expect(reads).toBe(1);

    const refetched = refetchLibraryAgentLists(queryClient);
    releaseFirstRead("read before the delete");
    await refetched;

    expect(reads).toBe(2);
    expect(queryClient.getQueryData(FAVORITES)).toBe("read after the delete");
  });
});
