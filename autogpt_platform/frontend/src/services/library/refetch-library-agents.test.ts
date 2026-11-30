import { QueryClient, QueryObserver } from "@tanstack/react-query";
import { describe, expect, onTestFinished, test } from "vitest";
import { refetchLibraryAgentLists } from "./refetch-library-agents";

const ALL_LIST = ["/api/library/agents", { page: 1, page_size: 20 }];
const FAVORITES = ["/api/library/agents/favorites", { page: 1, page_size: 10 }];

describe("refetchLibraryAgentLists", () => {
  test("reads every Library list and the favorites again", async () => {
    const queryClient = new QueryClient();
    const reads: unknown[] = [];
    for (const queryKey of [ALL_LIST, FAVORITES]) {
      await queryClient.fetchQuery({
        queryKey,
        queryFn: () => {
          reads.push(queryKey[0]);
          return reads.length;
        },
      });
    }

    await refetchLibraryAgentLists(queryClient);

    expect(reads).toEqual([
      "/api/library/agents",
      "/api/library/agents/favorites",
      "/api/library/agents",
      "/api/library/agents/favorites",
    ]);
  });

  test("a favorites read sent before it, on the list's first load, isn't what the list ends with", async () => {
    const queryClient = new QueryClient();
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
