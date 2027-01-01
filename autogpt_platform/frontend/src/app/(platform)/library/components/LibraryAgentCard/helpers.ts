import { InfiniteData, Query, QueryClient } from "@tanstack/react-query";

import {
  getGetV2GetLibraryAgentQueryKey,
  getGetV2ListFavoriteLibraryAgentsQueryKey,
  getGetV2ListLibraryAgentsQueryKey,
  getV2ListFavoriteLibraryAgentsResponse,
  getV2ListLibraryAgentsResponse,
} from "@/app/api/__generated__/endpoints/library/library";
import { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { OwnerType } from "@/app/api/__generated__/models/ownerType";
import { forgetDeleted } from "@/lib/react-query/forget-deleted";

// Folders are a person's own, so a workflow its team or organization owns goes
// in none, and the backend refuses to move one.
export function isInAPersonsLibrary(agent: Pick<LibraryAgent, "owner_type">) {
  return (
    agent.owner_type !== OwnerType.TEAM && agent.owner_type !== OwnerType.ORG
  );
}

interface UpdateFavoriteInQueriesParams {
  queryClient: QueryClient;
  agentId: string;
  agent: LibraryAgent;
  newIsFavorite: boolean;
}

export function updateFavoriteInQueries({
  queryClient,
  agentId,
  agent,
  newIsFavorite,
}: UpdateFavoriteInQueriesParams) {
  queryClient.setQueriesData(
    { queryKey: ["/api/library/agents"] },
    (
      oldData:
        | InfiniteData<getV2ListLibraryAgentsResponse, number | undefined>
        | undefined,
    ) => {
      if (!oldData?.pages) return oldData;

      return {
        ...oldData,
        pages: oldData.pages.map((page) => {
          if (page.status !== 200) return page;

          return {
            ...page,
            data: {
              ...page.data,
              agents: page.data.agents.map((currentAgent: LibraryAgent) =>
                currentAgent.id === agentId
                  ? { ...currentAgent, is_favorite: newIsFavorite }
                  : currentAgent,
              ),
            },
          };
        }),
      };
    },
  );

  queryClient.setQueriesData(
    {
      queryKey: ["/api/library/agents/favorites"],
      predicate: (query) => !(newIsFavorite && isSearchedQuery(query)),
    },
    (
      oldData:
        | InfiniteData<
            getV2ListFavoriteLibraryAgentsResponse,
            number | undefined
          >
        | undefined,
    ) => {
      if (!oldData?.pages) return oldData;

      if (newIsFavorite) {
        const exists = oldData.pages.some(
          (page) =>
            page.status === 200 &&
            page.data.agents.some(
              (currentAgent: LibraryAgent) => currentAgent.id === agentId,
            ),
        );

        if (!exists) {
          const firstPage = oldData.pages[0];
          if (firstPage?.status === 200) {
            const updatedAgent = {
              id: agent.id,
              name: agent.name,
              description: agent.description,
              graph_id: agent.graph_id,
              can_access_graph: agent.can_access_graph,
              creator_image_url: agent.creator_image_url,
              image_url: agent.image_url,
              owner_type: agent.owner_type,
              can_delete: agent.can_delete,
              is_favorite: true,
            };

            return {
              ...oldData,
              pages: [
                {
                  ...firstPage,
                  data: {
                    ...firstPage.data,
                    agents: [updatedAgent, ...firstPage.data.agents],
                    pagination: {
                      ...firstPage.data.pagination,
                      total_items: firstPage.data.pagination.total_items + 1,
                    },
                  },
                },
                ...oldData.pages.slice(1).map((page) =>
                  page.status === 200
                    ? {
                        ...page,
                        data: {
                          ...page.data,
                          pagination: {
                            ...page.data.pagination,
                            total_items: page.data.pagination.total_items + 1,
                          },
                        },
                      }
                    : page,
                ),
              ],
            };
          }
        }
      } else {
        const removedCount = oldData.pages.some(
          (page) =>
            page.status === 200 &&
            page.data.agents.some(
              (currentAgent: LibraryAgent) => currentAgent.id === agentId,
            ),
        )
          ? 1
          : 0;

        return {
          ...oldData,
          pages: oldData.pages.map((page) => {
            if (page.status !== 200) return page;

            return {
              ...page,
              data: {
                ...page.data,
                agents: page.data.agents.filter(
                  (currentAgent: LibraryAgent) => currentAgent.id !== agentId,
                ),
                pagination: {
                  ...page.data.pagination,
                  total_items: page.data.pagination.total_items - removedCount,
                },
              },
            };
          }),
        };
      }

      return oldData;
    },
  );
}

function isSearchedQuery(query: Query) {
  const params = query.queryKey[1];
  return (
    typeof params === "object" &&
    params !== null &&
    "search_term" in params &&
    Boolean(params.search_term)
  );
}

/** A workflow was deleted: it is gone at once from the lists as they were last
 *  read, and they are read again meanwhile. Nobody has to wait for that. */
export function forgetWorkflow(queryClient: QueryClient, agentId: string) {
  function without(
    list: getV2ListLibraryAgentsResponse,
  ): getV2ListLibraryAgentsResponse {
    if (list.status !== 200) return list;
    const agents = list.data.agents.filter(({ id }) => id !== agentId);
    return { ...list, data: { ...list.data, agents } };
  }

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
        ? { ...list, pages: list.pages.map(without) }
        : without(list);
    });
    void queryClient.invalidateQueries({ queryKey });
  }
  forgetDeleted(queryClient, getGetV2GetLibraryAgentQueryKey(agentId)[0]);
}
