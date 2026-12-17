import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import { PLAN_REQUIRED_MESSAGE } from "@/features/chat/chatErrors";
import { ApiError } from "@/lib/api/client";
import { expertActivityKeys, startExpertDesktop } from "@/lib/api/expertActivity";

const OPEN_FAILED = "Couldn't open the screen. Try again.";

export function useWatchComputer(expertID: string) {
  const queryClient = useQueryClient();
  const [link, setLink] = useState<string | null>(null);
  const open = useMutation({
    mutationFn: () => startExpertDesktop(expertID),
    onSuccess(stream) {
      setLink(stream.url);
      void queryClient.invalidateQueries({ queryKey: expertActivityKeys.computer(expertID) });
    },
  });

  function errorText() {
    if (!open.isError) return null;
    if (open.error instanceof ApiError && open.error.status === 402) {
      return PLAN_REQUIRED_MESSAGE;
    }
    // The server words a usage refusal for the person reading it.
    if (open.error instanceof ApiError && open.error.status === 429) {
      return open.error.message;
    }
    return OPEN_FAILED;
  }

  function watch() {
    open.mutate();
  }

  function close() {
    setLink(null);
  }

  return {
    link,
    watch,
    close,
    isOpening: open.isPending,
    error: errorText(),
  };
}
