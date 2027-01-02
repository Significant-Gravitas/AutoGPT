"use client";

import type { ExecutorMachine } from "@/app/api/__generated__/models/executorMachine";
import { useCopilotTenantScope } from "@/app/(platform)/copilot/CopilotTenantScopeContext";
import { useConnectedComputers } from "@/app/(platform)/copilot/hooks/useConnectedComputers";
import {
  MAX_CHAT_FOLDERS,
  useCopilotUIStore,
} from "@/app/(platform)/copilot/store";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { useEffect, useState } from "react";
import { projectsForMachine } from "../../../Projects/helpers";
import { useLocalProjects } from "../../../Projects/useLocalProjects";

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
  if (target.kind !== "local") return;
  if (
    target.browseID ||
    target.directoryRef ||
    target.displayPath ||
    target.projectID
  ) {
    state.setNewChatExecutionTarget({
      ...target,
      browseID: null,
      directoryRef: null,
      displayPath: null,
      extraFolders: undefined,
      ...(target.projectID ? { projectID: null, projectName: null } : {}),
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
  // The menu, the folder dialog or the setup steps. A choice that goes stale
  // while nobody looks is caught when the menu next opens, or when the chat is
  // created.
  const isLooking = isMenuOpen || isSetupOpen || (isLocal && isOpen);
  const computers = useConnectedComputers({ isLooking });
  const { machines, refusal, hasChecked } = computers;
  const { organizationId } = useCopilotTenantScope();

  useEffect(
    function forgetWhatWasSaidInAnotherOrganization() {
      return () => setError(null);
    },
    [organizationId, setError],
  );

  // Asked for only when the person opens the project menu, so a chat that
  // never uses projects never asks for them.
  const [isProjectMenuOpen, setProjectMenuOpen] = useState(false);
  const isProjectsEnabled = useGetFlag(Flag.LOCAL_PC_PROJECTS);
  const savedProjects = useLocalProjects(isLocal && isProjectMenuOpen);
  const projects = projectsForMachine(
    savedProjects.projects,
    target.kind === "local" ? target.machineID : null,
  );

  useEffect(
    function reconcileSelectedMachine() {
      if (target.kind !== "local" || !hasChecked) return;
      // A computer chosen while the organization still allowed it.
      if (refusal) {
        setTarget({ kind: "cloud" });
        setError(refusal);
        setOpen(false);
        return;
      }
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
            extraFolders: undefined,
            ...(target.projectID ? { projectID: null, projectName: null } : {}),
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
    [machines, refusal, hasChecked, setError, setOpen, setTarget, target],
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
    if (isSame && (target.directoryRef || target.projectID)) return;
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
    // Folders already picked on this computer stay, unless one is the folder
    // just chosen as the first.
    const keptExtras =
      target.kind === "local" && target.machineID === machine.machine_id
        ? (target.extraFolders ?? []).filter(
            (folder) => folder.displayPath !== displayPath,
          )
        : [];
    setTarget({
      kind: "local",
      machineID: machine.machine_id,
      machineLabel: machine.display_name,
      connectionID: machine.connection_id,
      browseID,
      directoryRef,
      displayPath,
      extraFolders: keptExtras.length ? keptExtras : undefined,
    });
    setError(null);
    setOpen(false);
  }

  // Another folder for the new chat, up to the most a chat can use. The
  // same folder twice is kept once.
  function addExtraFolder(
    machine: ExecutorMachine,
    browseID: string,
    directoryRef: string,
    displayPath: string,
  ) {
    if (target.kind !== "local" || target.machineID !== machine.machine_id) {
      return;
    }
    const extras = target.extraFolders ?? [];
    const taken = [target.displayPath, ...extras.map((f) => f.displayPath)];
    if (taken.includes(displayPath)) {
      setError("That folder is already part of this chat.");
      setOpen(false);
      return;
    }
    if (extras.length + 1 >= MAX_CHAT_FOLDERS) {
      setError(`A chat can use up to ${MAX_CHAT_FOLDERS} folders.`);
      setOpen(false);
      return;
    }
    setTarget({
      ...target,
      extraFolders: [...extras, { browseID, directoryRef, displayPath }],
    });
    setError(null);
    setOpen(false);
  }

  // A saved project stands in for the folders: choosing one drops any folder
  // picked by hand, and picking a folder by hand drops the project.
  function selectProject(project: { id: string; name: string }) {
    if (target.kind !== "local" || !target.machineID) return;
    setTarget({
      ...target,
      browseID: null,
      directoryRef: null,
      displayPath: null,
      extraFolders: undefined,
      projectID: project.id,
      projectName: project.name,
    });
    setError(null);
  }

  function clearProject() {
    if (target.kind !== "local") return;
    setTarget({ ...target, projectID: null, projectName: null });
  }

  function removeExtraFolder(directoryRef: string) {
    if (target.kind !== "local") return;
    setTarget({
      ...target,
      extraFolders: (target.extraFolders ?? []).filter(
        (folder) => folder.directoryRef !== directoryRef,
      ),
    });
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
    refusal,
    hasCheckedMachines: hasChecked,
    isLoadingMachines: computers.isLoading,
    isRefreshingMachines: computers.isRefreshing,
    isMachinesError: computers.isError,
    retryMachines: computers.retry,
    selectCloud,
    selectMachine,
    selectDirectory,
    addExtraFolder,
    removeExtraFolder,
    selectProject,
    clearProject,
    projects,
    isProjectsEnabled,
    setProjectMenuOpen,
    isLoadingProjects: savedProjects.isLoading,
    isProjectsError: savedProjects.isError,
    retryProjects: savedProjects.retry,
  };
}
