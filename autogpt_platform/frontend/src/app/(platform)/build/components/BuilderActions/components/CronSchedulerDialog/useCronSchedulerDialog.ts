import type { ScheduleCreationRequest } from "@/app/api/__generated__/models/scheduleCreationRequest";
import { usePostV1CreateExecutionSchedule } from "@/app/api/__generated__/endpoints/schedules/schedules";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { useUserTimezone } from "@/lib/hooks/useUserTimezone";
import { getTimezoneDisplayName } from "@/lib/timezone-utils";
import { invalidateAllScheduleQueries } from "@/services/schedules/invalidate-schedules";
import { describeScheduleCreateError } from "@/services/schedules/schedule-create-error";
import {
  forgetScheduleCreateKey,
  withScheduleCreateKey,
} from "@/services/schedules/schedule-create-key";
import { useQueryClient } from "@tanstack/react-query";
import { parseAsInteger, parseAsString, useQueryStates } from "nuqs";
import { useEffect, useState } from "react";
import { useWorkPlace } from "@/components/contextual/TeamPicker/useWorkPlace";
import { useGraphStore } from "@/app/(platform)/build/stores/graphStore";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { useBuilderTenantScope } from "@/app/(platform)/build/hooks/useBuilderTenantScope";

export function useCronSchedulerDialog({
  open,
  setOpen,
  inputs,
  credentials,
  defaultCronExpression = "",
}: {
  open: boolean;
  setOpen: (open: boolean) => void;
  inputs: ScheduleCreationRequest["inputs"];
  credentials: ScheduleCreationRequest["credentials"];
  defaultCronExpression?: string;
}) {
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const userId = useAuthStore((state) => state.user?.id);
  const [cronExpression, setCronExpression] = useState<string>("");
  const [scheduleName, setScheduleName] = useState<string>("");
  const tenantScope = useBuilderTenantScope();
  const [scheduleNameError, setScheduleNameError] = useState<string>("");

  const [{ flowID, flowVersion }] = useQueryStates({
    flowID: parseAsString,
    flowVersion: parseAsInteger,
    flowExecutionID: parseAsString,
  });

  const userTimezone = useUserTimezone();
  const timezoneDisplay = getTimezoneDisplayName(userTimezone || "UTC");
  const savedTeamId = useGraphStore((state) =>
    state.loadedGraph?.id === flowID ? state.loadedGraph?.team_id : null,
  );
  // The schedule goes with its workflow: the server runs it only there.
  const place = useWorkPlace(
    flowID
      ? {
          organizationId: tenantScope.organizationId,
          teamId: tenantScope.teamId ?? savedTeamId,
        }
      : null,
  );

  const { mutateAsync: createSchedule, isPending: isCreatingSchedule } =
    usePostV1CreateExecutionSchedule({
      request: getTenantRequestInit(
        tenantScope.organizationId,
        tenantScope.teamId,
        tenantScope.isReady,
      ),
      mutation: {
        onSuccess: (response, create) => {
          forgetScheduleCreateKey({ userId, create });
          if (response.status === 200) {
            setOpen(false);
            toast({
              title: "Schedule created",
              description: "Schedule created successfully",
            });
            invalidateAllScheduleQueries(queryClient, flowID ?? undefined);
          }
        },
        onError: (error, create) => {
          forgetScheduleCreateKey({ userId, create, error });
          const { shouldRefresh, toast: errorToast } =
            describeScheduleCreateError(error);
          if (shouldRefresh) {
            invalidateAllScheduleQueries(queryClient, create.graphId);
          }
          toast({
            variant: "destructive",
            title: "Failed to create schedule",
            ...errorToast,
          });
        },
      },
    });

  const isReady = flowID !== null && tenantScope.isReady;

  useEffect(() => {
    if (open) {
      setCronExpression(defaultCronExpression);
    }
  }, [open, defaultCronExpression]);

  useEffect(() => {
    if (open) {
      setScheduleName("");
      setScheduleNameError("");
    }
  }, [open]);

  function handleScheduleNameChange(name: string) {
    setScheduleName(name);
    if (name.trim() !== "") {
      setScheduleNameError("");
    }
  }

  async function handleCreateSchedule() {
    if (!isReady) return;
    if (!scheduleName || scheduleName.trim() === "") {
      setScheduleNameError("Schedule name is required");
      toast({
        variant: "destructive",
        title: "Invalid schedule",
        description: "Please enter a schedule name",
      });
      return;
    }

    if (!cronExpression || cronExpression.trim() === "") {
      toast({
        variant: "destructive",
        title: "Invalid schedule",
        description: "Please enter a valid cron expression",
      });
      return;
    }

    await createSchedule(
      withScheduleCreateKey({
        userId,
        create: {
          graphId: flowID || "",
          data: {
            name: scheduleName.trim(),
            graph_version: flowID ? flowVersion : undefined,
            cron: cronExpression,
            inputs: inputs,
            credentials: credentials,
          },
        },
      }),
    );
  }

  return {
    cronExpression,
    setCronExpression,
    userTimezone,
    timezoneDisplay,
    handleCreateSchedule,
    setScheduleName: handleScheduleNameChange,
    scheduleName,
    scheduleNameError,
    isCreatingSchedule,
    place,
    isReady,
  };
}
