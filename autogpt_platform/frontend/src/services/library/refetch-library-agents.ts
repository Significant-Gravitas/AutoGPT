import {
  getGetV2ListFavoriteLibraryAgentsQueryKey,
  getGetV2ListLibraryAgentsQueryKey,
} from "@/app/api/__generated__/endpoints/library/library";
import type { QueryClient } from "@tanstack/react-query";

// A workflow is listed under two keys: the Library's lists
// (/api/library/agents: All, a folder, a search, the briefing) and its
// favorites (/api/library/agents/favorites). A key matches by whole elements,
// so the first never reaches the second. Deleting a workflow refreshes both,
// or Favorites keeps showing it, and counting it, until a reload.
export async function refetchLibraryAgentLists(queryClient: QueryClient) {
  const libraryLists = getGetV2ListLibraryAgentsQueryKey();
  const favorites = getGetV2ListFavoriteLibraryAgentsQueryKey();
  // A list still on its first load would only join a read sent before the
  // delete, so that read is cancelled first.
  await Promise.all(
    [libraryLists, favorites].map((queryKey) =>
      queryClient.cancelQueries({ queryKey }),
    ),
  );
  await Promise.all([
    // All of them, so a workflow's page goes back to a Library that already
    // leaves the workflow out.
    queryClient.refetchQueries({ queryKey: libraryLists }),
    // The ones on screen now; the rest, one per recent search, are read again
    // when next shown.
    queryClient.invalidateQueries({ queryKey: favorites }),
  ]);
}
