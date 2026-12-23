"use client";

import {
  getGetV2GetSessionQueryKey,
  deleteV2RemoveLocalFolder,
  postV2AddLocalFolder,
} from "@/app/api/__generated__/endpoints/chat/chat";
import { useGetExperimentalListLocalExecutors } from "@/app/api/__generated__/endpoints/copilot/copilot";
import type { DirectoryEntry } from "@/app/api/__generated__/models/directoryEntry";
import type { ExecutorMachine } from "@/app/api/__generated__/models/executorMachine";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { useCopilotTenantScope } from "../../CopilotTenantScopeContext";

const NO_MACHINES: ExecutorMachine[] = [];

interface Props {
  sessionID: string | null;
  machineID: string | null | undefined;
}

// Adding a folder to a running chat, and taking one away. Either applies
// from the next message, so the chat's own list is refetched to show it.
export function useChatFolders({ sessionID, machineID }: Props) {
  const queryClient = useQueryClient();
  // The chat's own organization and team, not the nav's: the routes check
  // them, and a chat opened from a link can belong to another scope.
  const tenantScope = useCopilotTenantScope();
  const requestInit = getTenantRequestInit(
    tenantScope.organizationId,
    tenantScope.teamId,
  );
  const [isPickerOpen, setPickerOpen] = useState(false);
  const [isBusy, setBusy] = useState(false);

  const machinesQuery = useGetExperimentalListLocalExecutors({
    query: {
      enabled: isPickerOpen,
      refetchInterval: 3_000,
      staleTime: 2_000,
    },
  });
  const machines =
    machinesQuery.data?.status === 200
      ? machinesQuery.data.data.executors
      : NO_MACHINES;

  function refreshSession() {
    if (!sessionID) return Promise.resolve();
    return queryClient.invalidateQueries({
      queryKey: getGetV2GetSessionQueryKey(sessionID),
    });
  }

  function addFolder(
    machine: ExecutorMachine,
    browseID: string,
    directory: DirectoryEntry,
  ) {
    if (!sessionID || machine.machine_id !== machineID)
      return Promise.resolve();
    setPickerOpen(false);
    setBusy(true);
    return postV2AddLocalFolder(
      sessionID,
      {
        expected_connection_id: machine.connection_id,
        browse_id: browseID,
        directory_ref: directory.directory_ref,
      },
      requestInit,
    )
      .then((response) => {
        if (response.status !== 200) {
          toast({
            variant: "destructive",
            title: "Could not add the folder",
            description: failureText(
              response.status,
              "Check that your computer is connected and try again.",
            ),
          });
          return;
        }
        toast({
          title: "Folder added",
          description: "The expert can use it from your next message.",
        });
        return refreshSession();
      })
      .catch((error: unknown) => {
        toast({
          variant: "destructive",
          title: "Could not add the folder",
          description: refusalText(
            error,
            "Check that your computer is connected and try again.",
          ),
        });
      })
      .finally(() => setBusy(false));
  }

  function removeFolder(folderID: string) {
    if (!sessionID) return Promise.resolve();
    setBusy(true);
    return deleteV2RemoveLocalFolder(sessionID, folderID, requestInit)
      .then((response) => {
        if (response.status !== 200) {
          toast({
            variant: "destructive",
            title: "Could not remove the folder",
            description: "Try again in a moment.",
          });
          return;
        }
        return refreshSession();
      })
      .catch((error: unknown) => {
        toast({
          variant: "destructive",
          title: "Could not remove the folder",
          description: refusalText(error, "Try again in a moment."),
        });
      })
      .finally(() => setBusy(false));
  }

  return {
    isPickerOpen,
    setPickerOpen,
    isBusy,
    machines,
    isLoadingMachines: machinesQuery.isLoading,
    isMachinesError: machinesQuery.isError,
    isRefreshingMachines: machinesQuery.isFetching,
    retryMachines: machinesQuery.refetch,
    addFolder,
    removeFolder,
  };
}

// The server's own reason when it refused the request (an ApiError carries
// the HTTP status), so "already added" or "at the limit" is not reported as a
// connection problem. A transport failure keeps the generic advice.
function refusalText(error: unknown, fallback: string) {
  if (error instanceof ApiError && error.status >= 400 && error.status < 500) {
    return error.message || failureText(error.status, fallback);
  }
  return fallback;
}

function failureText(status: number, fallback: string) {
  if (status === 409) {
    return "That folder is already in this chat, or the chat is at its limit of 4 folders.";
  }
  return fallback;
}
