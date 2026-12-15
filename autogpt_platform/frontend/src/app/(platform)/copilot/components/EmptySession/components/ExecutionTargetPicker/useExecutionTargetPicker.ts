"use client";

import { useGetExperimentalListLocalExecutors } from "@/app/api/__generated__/endpoints/copilot/copilot";
import type { ExecutorMachine } from "@/app/api/__generated__/models/executorMachine";
import { useCopilotUIStore } from "@/app/(platform)/copilot/store";
import { useEffect, useState } from "react";

// Asked for only while the person is looking at the list (the menu, the
// folder dialog or the setup steps), where a computer that connects or goes
// shows up within 3 s. A choice that goes stale while nobody looks is caught
// when the menu next opens, or when the chat is created.
const EXECUTOR_POLL_INTERVAL_MS = 3_000;
const NO_MACHINES: ExecutorMachine[] = [];

function localTargetForMachine(machine: ExecutorMachine) {
  return {
    kind: "local" as const,
    machineID: machine.machine_id,
    machineLabel: machine.display_name,
    connectionID: machine.connection_id,
    browseID: null,
    directoryRef: null,
    displayPath: null,
  };
}

function invalidateDirectorySelection(message: string) {
  const state = useCopilotUIStore.getState();
  const target = state.newChatExecutionTarget;
  if (
    target.kind === "local" &&
    (target.browseID || target.directoryRef || target.displayPath)
  ) {
    state.setNewChatExecutionTarget({
      ...target,
      browseID: null,
      directoryRef: null,
      displayPath: null,
    });
  }
  state.setExecutionTargetError(message);
}

export function useExecutionTargetPicker() {
  const target = useCopilotUIStore((state) => state.newChatExecutionTarget);
  const setTarget = useCopilotUIStore(
    (state) => state.setNewChatExecutionTarget,
  );
  const isOpen = useCopilotUIStore(
    (state) => state.isExecutionTargetPickerOpen,
  );
  const setOpen = useCopilotUIStore(
    (state) => state.setExecutionTargetPickerOpen,
  );
  const error = useCopilotUIStore((state) => state.executionTargetError);
  const setError = useCopilotUIStore((state) => state.setExecutionTargetError);
  const [isMenuOpen, setMenuOpen] = useState(false);
  const [isSetupOpen, setSetupOpen] = useState(false);
  const isLocal = target.kind === "local";
  const isLooking = isMenuOpen || isSetupOpen || (isLocal && isOpen);

  const machinesQuery = useGetExperimentalListLocalExecutors({
    query: {
      enabled: isLooking,
      refetchInterval: EXECUTOR_POLL_INTERVAL_MS,
      staleTime: 2_000,
    },
  });

  const machines =
    machinesQuery.data?.status === 200
      ? machinesQuery.data.data.executors
      : NO_MACHINES;

  useEffect(
    function reconcileSelectedMachine() {
      if (target.kind !== "local" || !machinesQuery.isSuccess) return;
      if (!target.machineID) return;

      const connectedMachine = machines.find(
        (machine) => machine.machine_id === target.machineID,
      );
      // Gone: the chat stays on that computer, which can come back, rather
      // than moving to another one the person did not choose.
      if (!connectedMachine) {
        if (target.connectionID || target.directoryRef) {
          setTarget({
            ...target,
            connectionID: null,
            browseID: null,
            directoryRef: null,
            displayPath: null,
          });
          setError(
            `${target.machineLabel ?? "The chosen computer"} is offline. Reconnect it, or choose another computer under Run on.`,
          );
        }
        return;
      }

      if (connectedMachine.connection_id !== target.connectionID) {
        setTarget(localTargetForMachine(connectedMachine));
        setError(
          `${connectedMachine.display_name} reconnected. Choose the folder again.`,
        );
      }
    },
    [machines, machinesQuery.isSuccess, setError, setTarget, target],
  );

  function selectCloud() {
    setTarget({ kind: "cloud" });
    setError(null);
    setOpen(false);
  }

  // A chat on a computer needs a folder on it, so choosing one goes straight
  // on to its folders. Choosing the computer already in use keeps its folder.
  function selectMachine(machineID: string) {
    const machine = machines.find((item) => item.machine_id === machineID);
    if (!machine) return;
    const isSame =
      target.kind === "local" &&
      target.machineID === machine.machine_id &&
      target.connectionID === machine.connection_id;
    if (isSame && target.directoryRef) return;
    if (!isSame) setTarget(localTargetForMachine(machine));
    setError(null);
    setOpen(true);
  }

  function selectDirectory(
    machine: ExecutorMachine,
    browseID: string,
    directoryRef: string,
    displayPath: string,
  ) {
    setTarget({
      kind: "local",
      machineID: machine.machine_id,
      machineLabel: machine.display_name,
      connectionID: machine.connection_id,
      browseID,
      directoryRef,
      displayPath,
    });
    setError(null);
    setOpen(false);
  }

  return {
    target,
    isOpen,
    setOpen,
    isMenuOpen,
    setMenuOpen,
    isSetupOpen,
    setSetupOpen,
    error,
    invalidateDirectorySelection,
    machines,
    hasCheckedMachines: machinesQuery.isSuccess,
    isLoadingMachines: machinesQuery.isLoading,
    isRefreshingMachines: machinesQuery.isFetching,
    isMachinesError: machinesQuery.isError,
    retryMachines: machinesQuery.refetch,
    selectCloud,
    selectMachine,
    selectDirectory,
  };
}
