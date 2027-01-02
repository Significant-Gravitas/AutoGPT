import {
  type getV1GetSpecificGraphResponse,
  useGetV1GetSpecificGraph,
} from "@/app/api/__generated__/endpoints/graphs/graphs";
import { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import {
  getBoundStepInputs,
  getSavedNodeCredentials,
  getStepInputs,
} from "@/components/contextual/CredentialsInput/components/CredentialsGroupedView/node-credentials";
import { CredentialsMetaInput } from "@/lib/autogpt-server-api/types";
import { retryUnlessClientError } from "../../../helpers";

const NO_NODE_CREDENTIALS: CredentialsMetaInput[] = [];

function selectNodeCredentials(response: getV1GetSpecificGraphResponse) {
  const graph = okData(response);
  const graphs = graph ? [graph, ...(graph.sub_graphs ?? [])] : [];
  return {
    nodeCredentials: getSavedNodeCredentials(getStepInputs(graphs)),
    stepInputs: getBoundStepInputs(graphs, graph?.credentials_input_schema),
  };
}

/**
 * The credentials picked on the agent's steps in the builder, its
 * sub-workflows' steps included. Only the graph's owner gets them back: the
 * API strips them for everyone else.
 */
export function useSavedNodeCredentials(
  agent: LibraryAgent | undefined,
  enabled: boolean,
) {
  const { data, isPending, isError, isFetching, refetch } =
    useGetV1GetSpecificGraph(
      agent?.graph_id ?? "",
      { version: agent?.graph_version },
      {
        request: getTenantRequestInit(agent?.organization_id, agent?.team_id),
        query: {
          enabled: enabled && !!agent,
          retry: retryUnlessClientError,
          // The query key includes the immutable saved workflow version.
          staleTime: Infinity,
          select: selectNodeCredentials,
        },
      },
    );

  // A failed read says nothing about the steps' keys; one that fails again
  // after loading keeps the keys it had.
  const hasNodeCredentialsError = enabled && isError && data === undefined;

  return {
    nodeCredentials: data?.nodeCredentials ?? NO_NODE_CREDENTIALS,
    stepInputs: data?.stepInputs,
    isLoadingNodeCredentials: enabled && isPending,
    hasNodeCredentialsError,
    isRetryingNodeCredentials: hasNodeCredentialsError && isFetching,
    retryNodeCredentials: () => {
      void refetch();
    },
  };
}
