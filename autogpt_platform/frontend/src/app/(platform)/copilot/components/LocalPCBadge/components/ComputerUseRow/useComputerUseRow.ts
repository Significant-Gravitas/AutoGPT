import {
  getGetExperimentalGetSessionExecutorQueryKey,
  useDeleteExperimentalStopAllowingComputerUse,
} from "@/app/api/__generated__/endpoints/copilot/copilot";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useQueryClient } from "@tanstack/react-query";
import { useRef } from "react";

export function useComputerUseRow(sessionID: string) {
  const queryClient = useQueryClient();
  const lineRef = useRef<HTMLDivElement>(null);

  function readAgain() {
    return queryClient.invalidateQueries({
      queryKey: getGetExperimentalGetSessionExecutorQueryKey(sessionID),
    });
  }

  const { mutate, isPending } = useDeleteExperimentalStopAllowingComputerUse({
    mutation: {
      onSuccess: async () => {
        await readAgain();
        // The button is gone with the yes, so what it changed is read instead.
        lineRef.current?.focus();
        toast({
          title: "Computer use is no longer allowed",
          description: "An action that is already running finishes first.",
        });
      },
      onError: () => {
        void readAgain();
        toast({
          variant: "destructive",
          title: "Could not stop computer use",
          description: "It is still allowed. Try again.",
        });
      },
    },
  });

  return {
    lineRef,
    isStopping: isPending,
    stopAllowing: () => mutate({ sessionId: sessionID }),
  };
}
