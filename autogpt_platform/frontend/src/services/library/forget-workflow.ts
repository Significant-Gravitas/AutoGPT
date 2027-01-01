import {
  getGetV2GetLibraryAgentQueryKey,
  getGetV2ListFavoriteLibraryAgentsQueryKey,
  getGetV2ListLibraryAgentsQueryKey,
  type getV2ListLibraryAgentsResponse,
} from "@/app/api/__generated__/endpoints/library/library";
import { forgetDeleted } from "@/lib/react-query/forget-deleted";
import type { InfiniteData, QueryClient } from "@tanstack/react-query";

/** The loaded pages of one list without the workflow. Every page says how many
 *  there are in all, so each counts one less, if the workflow was among them. */
export function takeOut(
  pages: getV2ListLibraryAgentsResponse[],
  agentId: string,
) {
  const isListed = pages.some(
    (page) =>
      page.status === 200 && page.data.agents.some(({ id }) => id === agentId),
  );
  if (!isListed) return pages;

  return pages.map((page) => {
    if (page.status !== 200) return page;
    const { agents, pagination } = page.data;
    return {
      ...page,
      data: {
        ...page.data,
        agents: agents.filter(({ id }) => id !== agentId),
        pagination: { ...pagination, total_items: pagination.total_items - 1 },
      },
    };
  });
}

/** Takes a deleted workflow, and what was read of it, out of the cache: off
 *  every loaded list and its total, favorites included. Reads the lists that are
 *  on screen again, and the others when they are opened. */
export function forgetWorkflow(queryClient: QueryClient, agentId: string) {
  for (const queryKey of [
    getGetV2ListLibraryAgentsQueryKey(),
    getGetV2ListFavoriteLibraryAgentsQueryKey(),
  ]) {
    queryClient.setQueriesData<
      | getV2ListLibraryAgentsResponse
      | InfiniteData<getV2ListLibraryAgentsResponse>
    >({ queryKey }, (list) => {
      if (!list) return list;
      return "pages" in list
        ? { ...list, pages: takeOut(list.pages, agentId) }
        : takeOut([list], agentId)[0];
    });
    void queryClient.invalidateQueries({ queryKey });
  }
  forgetDeleted(queryClient, getGetV2GetLibraryAgentQueryKey(agentId)[0]);
}
