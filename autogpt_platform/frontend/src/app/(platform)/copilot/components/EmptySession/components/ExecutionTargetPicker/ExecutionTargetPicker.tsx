"use client";

import { LocalPCWarning } from "@/app/(platform)/copilot/components/LocalPCWarning/LocalPCWarning";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import {
  Cancel01Icon,
  Folder01Icon,
  FolderAddIcon,
} from "@hugeicons/core-free-icons";
import { useState } from "react";
import { ConnectComputerDialog } from "./components/ConnectComputerDialog/ConnectComputerDialog";
import { LocalFolderPicker } from "./components/LocalFolderPicker/LocalFolderPicker";
import { ProjectMenu } from "./components/ProjectMenu/ProjectMenu";
import { RunOnMenu } from "./components/RunOnMenu/RunOnMenu";
import { folderName } from "./helpers";
import { MAX_CHAT_FOLDERS } from "@/app/(platform)/copilot/store";
import { useAnotherComputer } from "./useAnotherComputer";
import { useExecutionTargetPicker } from "./useExecutionTargetPicker";

// The row under the composer that says where the new chat runs: the cloud,
// or a connected computer and a folder on it.
export function ExecutionTargetPicker() {
  const picker = useExecutionTargetPicker();
  const [warningResolved, setWarningResolved] = useState(false);
  const target = picker.target;
  const isLocal = target.kind === "local";
  const isFolderDialogOpen = isLocal && warningResolved && picker.isOpen;
  const anotherComputer = useAnotherComputer({
    isSetupOpen: picker.isSetupOpen,
    hasCheckedMachines: picker.hasCheckedMachines,
    machines: picker.machines,
  });
  const chosen =
    target.kind === "local" && target.machineID
      ? {
          machineID: target.machineID,
          label: target.machineLabel ?? "Your computer",
        }
      : null;
  const displayPath = target.kind === "local" ? target.displayPath : null;
  const projectID = target.kind === "local" ? (target.projectID ?? null) : null;
  const projectName =
    target.kind === "local" ? (target.projectName ?? null) : null;
  const extraFolders =
    target.kind === "local" ? (target.extraFolders ?? []) : [];
  const connectionKey =
    target.kind === "local"
      ? `${target.machineID ?? ""}:${target.connectionID ?? ""}`
      : "";
  const addFolderKey = `${displayPath ?? ""}:${connectionKey}`;
  const [addingFolderFor, setAddingFolderFor] = useState<string | null>(null);
  // Add mode belongs to the primary folder it was opened for. A changed path
  // or connection drops it on this render, so a later recovery of the same
  // folder cannot bring add mode back.
  if (addingFolderFor !== null && addingFolderFor !== addFolderKey) {
    setAddingFolderFor(null);
  }
  const isAddingFolder = addingFolderFor === addFolderKey && !!displayPath;
  const canAddFolder =
    isLocal && !!displayPath && extraFolders.length + 1 < MAX_CHAT_FOLDERS;
  const isFolderPickerOpen =
    isFolderDialogOpen || (isLocal && warningResolved && isAddingFolder);

  function handleFolderPickerOpenChange(open: boolean) {
    picker.setOpen(open);
    if (!open) setAddingFolderFor(null);
  }

  function handleUseComputer(machineID: string) {
    picker.setSetupOpen(false);
    picker.selectMachine(machineID);
  }

  return (
    <>
      <div className="mt-2 flex min-w-0 items-center gap-1 px-1.5">
        <RunOnMenu
          isOpen={picker.isMenuOpen}
          onOpenChange={picker.setMenuOpen}
          machines={picker.machines}
          chosen={chosen}
          refusal={picker.refusal}
          isLoading={picker.isLoadingMachines}
          isError={picker.isMachinesError}
          onSelectCloud={picker.selectCloud}
          onSelectMachine={picker.selectMachine}
          onConnect={() => picker.setSetupOpen(true)}
        />
        {isLocal ? (
          <>
            <span
              aria-hidden="true"
              className="h-4 w-px shrink-0 bg-separator"
            />
            {/* A project already chosen keeps its menu, to be dropped by. */}
            {chosen && (picker.isProjectsEnabled || projectID) ? (
              <ProjectMenu
                projects={picker.projects}
                chosenID={projectID}
                chosenName={projectName}
                isLoading={picker.isLoadingProjects}
                isError={picker.isProjectsError}
                onRetry={() => void picker.retryProjects()}
                onOpenChange={picker.setProjectMenuOpen}
                onSelect={picker.selectProject}
                onClear={picker.clearProject}
              />
            ) : null}
            {projectID ? null : (
              <Button
                type="button"
                variant="ghost"
                size="row"
                tone="quiet"
                leadingIcon={Folder01Icon}
                title={displayPath ?? undefined}
                aria-label={
                  displayPath
                    ? `Folder: ${displayPath}. Change folder`
                    : "Choose folder"
                }
                onClick={() => picker.setOpen(true)}
                className="min-w-0 shrink"
              >
                <span className="min-w-0 truncate">
                  {displayPath ? folderName(displayPath) : "Choose folder"}
                </span>
              </Button>
            )}
            {extraFolders.map((folder) => (
              <span
                key={folder.directoryRef}
                className="inline-flex min-w-0 shrink items-center"
              >
                <Text
                  as="span"
                  variant="small"
                  tone="secondary"
                  title={folder.displayPath}
                  className="min-w-0 truncate"
                >
                  + {folderName(folder.displayPath)}
                </Text>
                <Button
                  type="button"
                  variant="ghost"
                  size="icon-xs"
                  tone="quiet"
                  leadingIcon={Cancel01Icon}
                  aria-label={`Remove folder ${folder.displayPath}`}
                  onClick={() => picker.removeExtraFolder(folder.directoryRef)}
                />
              </span>
            ))}
            {canAddFolder ? (
              <Button
                type="button"
                variant="ghost"
                size="row"
                tone="quiet"
                leadingIcon={FolderAddIcon}
                onClick={() => {
                  setAddingFolderFor(addFolderKey);
                  picker.setOpen(true);
                }}
              >
                <span className="shrink-0">Add a folder</span>
              </Button>
            ) : null}
          </>
        ) : null}
      </div>

      {picker.error ? (
        <div className="mt-1 px-4">
          <Text
            role="alert"
            variant="small"
            weight="medium"
            tone="warning-strong"
            className="text-left"
          >
            {picker.error}
          </Text>
        </div>
      ) : null}

      {isLocal ? (
        <LocalPCWarning
          onResolved={setWarningResolved}
          onCancel={picker.selectCloud}
        />
      ) : null}

      <LocalFolderPicker
        key={
          target.kind === "local"
            ? `${target.machineID ?? "none"}:${target.connectionID ?? "none"}`
            : "cloud"
        }
        isOpen={isFolderPickerOpen}
        machines={picker.machines}
        selectedMachineID={chosen?.machineID ?? null}
        selectedMachineLabel={chosen?.label ?? null}
        refusal={picker.refusal}
        isLoadingMachines={picker.isLoadingMachines}
        isMachinesError={picker.isMachinesError}
        isRefreshingMachines={picker.isRefreshingMachines}
        onOpenChange={handleFolderPickerOpenChange}
        onRefreshMachines={() => void picker.retryMachines()}
        onSelectDirectory={(machine, browseID, directory) => {
          if (isAddingFolder && displayPath) {
            setAddingFolderFor(null);
            picker.addExtraFolder(
              machine,
              browseID,
              directory.directory_ref,
              directory.path,
            );
            return;
          }
          picker.selectDirectory(
            machine,
            browseID,
            directory.directory_ref,
            directory.path,
          );
        }}
        onStale={picker.invalidateDirectorySelection}
      />

      <ConnectComputerDialog
        isOpen={picker.isSetupOpen}
        onOpenChange={picker.setSetupOpen}
        hasComputers={picker.machines.length > 0}
        refusal={picker.refusal}
        isRefreshing={picker.isRefreshingMachines}
        onRefresh={() => void picker.retryMachines()}
        anotherComputer={anotherComputer}
        onUseComputer={handleUseComputer}
      />
    </>
  );
}
