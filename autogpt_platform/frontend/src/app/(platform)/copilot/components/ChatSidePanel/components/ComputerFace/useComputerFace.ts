"use client";

import { useQueryClient } from "@tanstack/react-query";
import {
  getGetV2GetSessionComputerQueryKey,
  useGetV2GetSessionComputer,
  usePostV2StartSessionDesktop,
} from "@/app/api/__generated__/endpoints/chat/chat";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useCopilotUIStore } from "../../../../store";
import { desktopStartFailure } from "../../../ArtifactPanel/components/desktopStartFailure";

export type ComputerMood = "asleep" | "waking" | "awake";

/** The chat's computer: whether it is awake, its live screen once there is
 *  one, and the single action that wakes it and opens that screen. */
export function useComputerFace(sessionId: string) {
  const queryClient = useQueryClient();
  const { toast } = useToast();
  const stream = useCopilotUIStore((s) => s.artifactPanel.computer);
  const registerComputerStream = useCopilotUIStore(
    (s) => s.registerComputerStream,
  );

  const computerQuery = useGetV2GetSessionComputer(sessionId, {
    query: {
      select: (res) => okData(res) ?? null,
      refetchInterval: 15_000,
    },
  });
  const computer = computerQuery.data ?? null;

  const { mutate: startDesktop, isPending } = usePostV2StartSessionDesktop({
    mutation: {
      onSuccess: (res) => {
        const next = okData(res);
        if (next) {
          registerComputerStream({
            url: next.url,
            sandbox_id: next.sandbox_id,
            provider: next.provider ?? "e2b",
          });
        }
        queryClient.invalidateQueries({
          queryKey: getGetV2GetSessionComputerQueryKey(sessionId),
        });
      },
      onError: (error) => {
        toast({
          title: "Could not open the computer",
          description: desktopStartFailure(error),
          variant: "destructive",
        });
      },
    },
  });

  const isRunning = computer?.box?.state === "running";
  const mood: ComputerMood = isPending
    ? "waking"
    : stream || isRunning
      ? "awake"
      : "asleep";

  return {
    stream,
    mood,
    isUnavailable: computer != null && !computer.e2b_active,
    open: () => startDesktop({ sessionId }),
  };
}
