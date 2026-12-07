"use client";

import { useExpertWorkflowCard } from "@/app/(platform)/team/[expertId]/components/useExpertWorkflowCard";
import { useGetV2GetLibraryAgent } from "@/app/api/__generated__/endpoints/library/library";
import type { ExpertWorkflowRef } from "@/app/api/__generated__/models/expertWorkflowRef";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { okData } from "@/app/api/helpers";
import { toDisplayName } from "@/components/renderers/InputRenderer/custom/CredentialField/helpers";
import { formatRunTime } from "../../RunDetail/helpers";

interface Args {
  workflow: ExpertWorkflowRef;
  expertId: string | null;
  schedules: GraphExecutionJobInfo[];
}

/** The workflow as its card on the expert's page sees it (status, run and
 *  trigger handling, builder link, keys it needs), plus its schedule. */
export function useWorkflowDetail({ workflow, expertId, schedules }: Args) {
  const agentQuery = useGetV2GetLibraryAgent(workflow.library_agent_id ?? "", {
    query: { enabled: !!workflow.library_agent_id, select: okData },
  });
  const libraryAgent = agentQuery.data ?? undefined;
  const card = useExpertWorkflowCard({
    workflow,
    libraryAgent,
    expertId: expertId ?? undefined,
  });
  const graphId = workflow.graph_id ?? libraryAgent?.graph_id ?? null;
  const schedule =
    schedules.find((item) => item.id === workflow.schedule_id) ??
    (graphId ? schedules.find((item) => item.graph_id === graphId) : null) ??
    null;

  return {
    ...card,
    libraryAgent,
    isAgentLoading: agentQuery.isLoading,
    graphId,
    cron: schedule?.cron ?? workflow.schedule_cron ?? null,
    nextRun: schedule ? formatRunTime(schedule.next_run_time) : null,
    providerNames: card.credentialProviders.map(toDisplayName),
  };
}
