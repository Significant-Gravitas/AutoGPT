import { usePostV1CreateExecutionSchedule as useCreateSchedule } from "@/app/api/__generated__/endpoints/schedules/schedules";
import { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { invalidateAllScheduleQueries } from "@/services/schedules/invalidate-schedules";
import { scheduleCreateErrorToast } from "@/services/schedules/schedule-create-error";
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
  const teamId = agent.team_id ?? null;
  const isReady = true;
  const hasTeams = false;
  function setTeamId(_teamId: string | null) {}
  const teamRequestInit = getTenantRequestInit(
    agent.organization_id ?? null,
    teamId,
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
        toast({
          title: "❌ Failed to create schedule",
          variant: "destructive",
          ...scheduleCreateErrorToast(error),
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
      if (!isReady) {
        return Promise.reject(new Error("Organization context is loading"));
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
      isReady,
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

    // Team ownership
    teamId,
    setTeamId,
    hasTeams,
    isReady,

    // Actions
    handleSchedule,
    handleSetScheduleName,
    handleSetCronExpression,
    resetForm,
  };
}
