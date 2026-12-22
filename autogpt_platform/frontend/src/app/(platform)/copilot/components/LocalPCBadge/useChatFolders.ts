"use client";

import {
  getGetV2GetSessionQueryKey,
  deleteV2RemoveLocalFolder,
  postV2AddLocalFolder,
} from "@/app/api/__generated__/endpoints/chat/chat";
import { useGetExperimentalListLocalExecutors } from "@/app/api/__generated__/endpoints/copilot/copilot";
import type { DirectoryEntry } from "@/app/api/__generated__/models/directoryEntry";
import type { ExecutorMachine } from "@/app/api/__generated__/models/executorMachine";
import { toast } from "@/components/molecules/Toast/use-toast";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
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
  const { organizationId, teamId } = useCopilotTenantScope();
  const tenantRequest = getTenantRequestInit(organizationId, teamId);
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

  // Refetches the chat so its folder list shows the change. A refetch that
  // fails is reported on its own: the folder change itself went through, but
  // the list on screen may be behind it.
  function refreshSession() {
    if (!sessionID) return Promise.resolve();
    return queryClient
      .refetchQueries(
        { queryKey: getGetV2GetSessionQueryKey(sessionID) },
        { throwOnError: true },
      )
      .catch(() => {
        toast({
          variant: "destructive",
          title: "Folder list may be out of date",
          description: "Reload the page to refresh it.",
        });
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
      tenantRequest,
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

  // The path the chat holds for a folder id right now, read after a fresh
  // fetch; undefined when it cannot be told.
  async function currentRoot(folderID: string) {
    if (!sessionID) return undefined;
    const queryKey = getGetV2GetSessionQueryKey(sessionID);
    await queryClient.refetchQueries({ queryKey }, { throwOnError: true });
    const cached = queryClient
      .getQueriesData<{
        status: number;
        data?: {
          metadata?: {
            execution_target?: {
              folders?: { folder_id: string; allowed_root: string }[];
            };
          };
        };
      }>({ queryKey })
      .map(([, data]) => data)
      .find((data) => data?.status === 200);
    if (cached?.status !== 200) return undefined;
    return cached.data?.metadata?.execution_target?.folders?.find(
      (folder) => folder.folder_id === folderID,
    )?.allowed_root;
  }

  // The folder is named by the path the person saw. The chat is refetched
  // first, and if that id now holds another folder (changed from another tab)
  // nothing is removed.
  async function removeFolder(folderID: string, shownRoot: string) {
    if (!sessionID) return;
    setBusy(true);
    try {
      const current = await currentRoot(folderID);
      if (current !== shownRoot) {
        toast({
          variant: "destructive",
          title: "The folders changed",
          description: "Nothing was removed. Check the list and try again.",
        });
        setBusy(false);
        return;
      }
    } catch {
      toast({
        variant: "destructive",
        title: "Could not check the folders",
        description: "Nothing was removed. Try again in a moment.",
      });
      setBusy(false);
      return;
    }
    return deleteV2RemoveLocalFolder(
      sessionID,
      folderID,
      {
        expected_root: shownRoot,
      },
      tenantRequest,
    )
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
