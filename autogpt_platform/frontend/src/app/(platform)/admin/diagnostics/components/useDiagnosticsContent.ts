import { useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import {
  useGetV2GetExecutionDiagnostics,
  useGetV2GetAgentDiagnostics,
  useGetV2GetScheduleDiagnostics,
  useGetV2GetMemoryHealth,
  getGetV2GetMemoryHealthQueryKey,
} from "@/app/api/__generated__/endpoints/admin/admin";
import type { ExecutionDiagnosticsResponse } from "@/app/api/__generated__/models/executionDiagnosticsResponse";
import type { AgentDiagnosticsResponse } from "@/app/api/__generated__/models/agentDiagnosticsResponse";
import type { MemoryHealthResponse } from "@/app/api/__generated__/models/memoryHealthResponse";
import type { ScheduleHealthMetrics } from "@/app/api/__generated__/models/scheduleHealthMetrics";

export function useDiagnosticsContent() {
  const queryClient = useQueryClient();
  const [memoryRefresh, setMemoryRefresh] = useState(false);
  const {
    data: executionResponse,
    isLoading: isLoadingExecutions,
    isError: isExecutionError,
    error: executionError,
    refetch: refetchExecutions,
  } = useGetV2GetExecutionDiagnostics();

  const {
    data: agentResponse,
    isLoading: isLoadingAgents,
    isError: isAgentError,
    error: agentError,
    refetch: refetchAgents,
  } = useGetV2GetAgentDiagnostics();

  const {
    data: scheduleResponse,
    isLoading: isLoadingSchedules,
    isError: isScheduleError,
    error: scheduleError,
    refetch: refetchSchedules,
  } = useGetV2GetScheduleDiagnostics();

  // Memory is checked on its own: a failing check must not hide the rest of
  // the page, and the check costs one tiny embedding request, so it is not
  // refetched on every window focus.
  const {
    data: memoryResponse,
    isLoading: isLoadingMemory,
    isError: isMemoryError,
    refetch: refetchMemory,
  } = useGetV2GetMemoryHealth(memoryRefresh ? { refresh: true } : undefined, {
    query: { refetchOnWindowFocus: false, retry: false },
  });

  const isLoading =
    isLoadingExecutions || isLoadingAgents || isLoadingSchedules;
  const isError = isExecutionError || isAgentError || isScheduleError;
  const error = executionError || agentError || scheduleError;

  const executionData = executionResponse?.data as
    | ExecutionDiagnosticsResponse
    | undefined;
  const agentData = agentResponse?.data as AgentDiagnosticsResponse | undefined;
  const scheduleData = scheduleResponse?.data as
    | ScheduleHealthMetrics
    | undefined;

  const memoryHealth = memoryResponse?.data as MemoryHealthResponse | undefined;

  const refresh = () => {
    if (memoryRefresh) {
      refetchMemory();
    } else {
      void queryClient.invalidateQueries({
        queryKey: getGetV2GetMemoryHealthQueryKey({ refresh: true }),
      });
      setMemoryRefresh(true);
    }
    refetchExecutions();
    refetchAgents();
    refetchSchedules();
  };

  return {
    executionData,
    agentData,
    scheduleData,
    memoryHealth,
    isLoadingMemory,
    isMemoryError,
    isLoading,
    isError,
    error,
    refresh,
  };
}
