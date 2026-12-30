import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { ApiError } from "@/lib/api/client";
import { listRoutineRuns, routineKeys } from "@/lib/api/routines";
import { resumeScheduledChat } from "@/lib/api/scheduledChats";

// A run that is still going shows its end without the sheet being reopened.
const RUNNING_REFRESH_MS = 10_000;
const RESUME_FAILED = "Couldn't resume it. Try again.";

export function useRoutineRuns(expertID: string | null, routineID: string) {
  const queryClient = useQueryClient();
  const runs = useQuery({
    queryKey: routineKeys.runs(expertID, routineID),
    queryFn: () => listRoutineRuns(expertID, routineID),
    refetchInterval: (query) =>
      query.state.data?.some((run) => run.status === "running") ? RUNNING_REFRESH_MS : false,
  });
  const resume = useMutation({
    mutationFn: () => resumeScheduledChat(routineID),
    onSettled() {
      void queryClient.invalidateQueries({ queryKey: ["schedules"] });
    },
  });

  // A 404 means it was not paused any more: nothing to say.
  const resumeFailed =
    resume.isError && !(resume.error instanceof ApiError && resume.error.status === 404);

  function resumeRoutine() {
    resume.mutate();
  }

  return {
    runs: runs.data ?? [],
    isLoading: runs.isPending,
    hasFailed: runs.isError && runs.data === undefined,
    retry: runs.refetch,
    resume: resumeRoutine,
    isResuming: resume.isPending,
    resumeError: resumeFailed ? RESUME_FAILED : null,
  };
}
