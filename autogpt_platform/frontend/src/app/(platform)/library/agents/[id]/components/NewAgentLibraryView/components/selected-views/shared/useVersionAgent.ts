import {
  type getV1GetSpecificGraphResponse,
  useGetV1GetSpecificGraph,
} from "@/app/api/__generated__/endpoints/graphs/graphs";
import type { GraphExecution } from "@/app/api/__generated__/models/graphExecution";
import type { GraphModel } from "@/app/api/__generated__/models/graphModel";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { retryUnlessClientError } from "../../../helpers";

interface Args {
  agent?: LibraryAgent;
  /** The run, or the schedule, whose workflow version is wanted. */
  source?: Pick<GraphExecution, "graph_id" | "graph_version">;
  /** Whether the workflow is wanted now: the form that needs it is opening. */
  enabled: boolean;
}

/**
 * The workflow at the version a run ran, or a schedule runs, for a form that
 * reruns or edits it. The library's entry describes the current version, so
 * another one is read from the server; nothing is read for the current one.
 */
export function useVersionAgent({ agent, source, enabled }: Args) {
  const isOtherVersion = Boolean(
    agent && source && source.graph_version !== agent.graph_version,
  );
  const isReading = enabled && isOtherVersion;
  const { data, isPending, isError, isFetching, refetch } =
    useGetV1GetSpecificGraph(
      source?.graph_id ?? "",
      { version: source?.graph_version },
      {
        request: getTenantRequestInit(agent?.organization_id, agent?.team_id),
        query: {
          enabled: isReading,
          retry: retryUnlessClientError,
          // A saved version never changes
          staleTime: Infinity,
          select: selectGraph,
        },
      },
    );

  // A read that fails once it has loaded keeps the version it had
  const hasError = isReading && isError && data === undefined;
  const versionAgent =
    agent && source && isOtherVersion
      ? data && getAgentAtVersion(agent, data, source.graph_version)
      : agent;

  return {
    versionAgent,
    isLoading: isReading && isPending,
    hasError,
    isRetrying: hasError && isFetching,
    retry: () => {
      void refetch();
    },
  };
}

function selectGraph(response: getV1GetSpecificGraphResponse) {
  return okData(response);
}

/**
 * The library's workflow as it was at a past version: what that version
 * asks for, the keys it takes and the checks it runs, and that version to run.
 * A rerun runs it, and Edit Schedule shows its key fields. Its trigger fields
 * stay the library's: neither sets up a trigger, and a rerun runs the task's
 * inputs, as Rerun does for a task whose keys still exist.
 */
function getAgentAtVersion(
  agent: LibraryAgent,
  graph: GraphModel,
  version: number,
): LibraryAgent {
  return {
    ...agent,
    graph_version: version,
    input_schema: graph.input_schema,
    credentials_input_schema: graph.credentials_input_schema,
    has_human_in_the_loop: graph.has_human_in_the_loop,
  };
}
