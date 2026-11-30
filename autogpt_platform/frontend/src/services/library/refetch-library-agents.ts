import {
  getGetV2ListFavoriteLibraryAgentsQueryKey,
  getGetV2ListLibraryAgentsQueryKey,
} from "@/app/api/__generated__/endpoints/library/library";
import type { QueryClient } from "@tanstack/react-query";

// A workflow is listed under two keys: the Library's lists
// (/api/library/agents: All, a folder, a search, the briefing) and its
// favorites (/api/library/agents/favorites). A key matches by whole elements,
// so the first never reaches the second. Deleting a workflow refetches both,
// or Favorites keeps showing it, and counting it, until a reload.
//
// A list still on its first load would only join a read sent before the
// delete, so that read is cancelled first.
export function refetchLibraryAgentLists(queryClient: QueryClient) {
  return Promise.all(
    [
      getGetV2ListLibraryAgentsQueryKey(),
      getGetV2ListFavoriteLibraryAgentsQueryKey(),
    ].map((queryKey) => {
      void queryClient.cancelQueries({ queryKey });
      return queryClient.refetchQueries({ queryKey });
    }),
  );
}
