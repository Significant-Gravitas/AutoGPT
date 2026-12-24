import { usePostV1CreateExecutionSchedule as useCreateSchedule } from "@/app/api/__generated__/endpoints/schedules/schedules";
import { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { invalidateAllScheduleQueries } from "@/services/schedules/invalidate-schedules";
import { describeScheduleCreateError } from "@/services/schedules/schedule-create-error";
import {
  forgetScheduleCreateKey,
  withScheduleCreateKey,
} from "@/services/schedules/schedule-create-key";
import { useQueryClient } from "@tanstack/react-query";
import { useCallback, useMemo, useState } from "react";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { defaultScheduleNameFor } from "./components/ModalScheduleSection/helpers";

interface UseScheduleAgentModalCallbacks {
  onCreateSchedule?: (schedule: GraphExecutionJobInfo) => void;
  onClose?: () => void;
}

export function useScheduleAgentModal(
  agent: LibraryAgent,
  inputValues: Record<string, any>,
  inputCredentials: Record<string, any>,
  callbacks?: UseScheduleAgentModalCallbacks,
) {
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const userId = useAuthStore((state) => state.user?.id);

  const defaultScheduleName = useMemo(
    () => defaultScheduleNameFor(agent.name),
    [agent.name],
  );
  const [scheduleName, setScheduleName] = useState(defaultScheduleName);
  const [cronExpression, setCronExpression] = useState(
    agent.recommended_schedule_cron || "0 9 * * 1",
  );
  // A schedule for a saved workflow belongs to that workflow's team.
  const teamRequestInit = getTenantRequestInit(
    agent.organization_id ?? null,
    agent.team_id ?? null,
  );

  const createScheduleMutation = useCreateSchedule({
    request: teamRequestInit,
    mutation: {
      onSuccess: (response, create) => {
        forgetScheduleCreateKey({ userId, create });
        if (response.status === 200) {
          toast({
            title: "Schedule created",
          });
          callbacks?.onCreateSchedule?.(response.data);
          invalidateAllScheduleQueries(queryClient, agent.graph_id);
          // Reset form
          setScheduleName(defaultScheduleName);
          setCronExpression(agent.recommended_schedule_cron || "0 9 * * 1");
          callbacks?.onClose?.();
        }
      },
      onError: (error: unknown, create) => {
        forgetScheduleCreateKey({ userId, create, error });
        const { shouldRefresh, toast: errorToast } =
          describeScheduleCreateError(error);
        if (shouldRefresh) {
          invalidateAllScheduleQueries(queryClient, create.graphId);
        }
        toast({
          title: "❌ Failed to create schedule",
          variant: "destructive",
          ...errorToast,
        });
      },
    },
  });

  const handleSchedule = useCallback(
    (scheduleName: string, cronExpression: string) => {
      if (!scheduleName.trim()) {
        toast({
          title: "⚠️ Schedule name required",
          description: "Please provide a name for your schedule.",
          variant: "destructive",
        });
        return Promise.reject(new Error("Schedule name required"));
      }

      return new Promise<void>((resolve, reject) => {
        createScheduleMutation.mutate(
          withScheduleCreateKey({
            userId,
            create: {
              graphId: agent.graph_id,
              data: {
                name: scheduleName,
                cron: cronExpression,
                inputs: inputValues,
                graph_version: agent.graph_version,
                credentials: inputCredentials,
              },
            },
          }),
          {
            onSuccess: () => resolve(),
            onError: (error) => reject(error),
          },
        );
      });
    },
    [
      agent.graph_id,
      agent.graph_version,
      inputValues,
      inputCredentials,
      createScheduleMutation,
      toast,
      userId,
    ],
  );

  const handleSetScheduleName = useCallback((name: string) => {
    setScheduleName(name);
  }, []);

  const handleSetCronExpression = useCallback((expression: string) => {
    setCronExpression(expression);
  }, []);

  const resetForm = useCallback(() => {
    setScheduleName(defaultScheduleName);
    setCronExpression(agent.recommended_schedule_cron || "0 9 * * 1");
  }, [defaultScheduleName, agent.recommended_schedule_cron]);

  return {
    // State
    scheduleName,
    cronExpression,

    // Loading state
    isCreatingSchedule: createScheduleMutation.isPending,

    // Actions
    handleSchedule,
    handleSetScheduleName,
    handleSetCronExpression,
    resetForm,
  };
}
