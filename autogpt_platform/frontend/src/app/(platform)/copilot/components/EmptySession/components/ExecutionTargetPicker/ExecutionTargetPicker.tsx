"use client";

import { LocalPCWarning } from "@/app/(platform)/copilot/components/LocalPCWarning/LocalPCWarning";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Folder01Icon } from "@hugeicons/core-free-icons";
import { useState } from "react";
import { ConnectComputerDialog } from "./components/ConnectComputerDialog/ConnectComputerDialog";
import { LocalFolderPicker } from "./components/LocalFolderPicker/LocalFolderPicker";
import { RunOnMenu } from "./components/RunOnMenu/RunOnMenu";
import { folderName } from "./helpers";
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
          </>
        ) : null}
      </div>

      {picker.error && isLocal ? (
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
        isOpen={isFolderDialogOpen}
        machines={picker.machines}
        selectedMachineID={chosen?.machineID ?? null}
        selectedMachineLabel={chosen?.label ?? null}
        isLoadingMachines={picker.isLoadingMachines}
        isMachinesError={picker.isMachinesError}
        isRefreshingMachines={picker.isRefreshingMachines}
        onOpenChange={picker.setOpen}
        onRefreshMachines={() => void picker.retryMachines()}
        onSelectDirectory={(machine, browseID, directory) =>
          picker.selectDirectory(
            machine,
            browseID,
            directory.directory_ref,
            directory.path,
          )
        }
        onStale={picker.invalidateDirectorySelection}
      />

      <ConnectComputerDialog
        isOpen={picker.isSetupOpen}
        onOpenChange={picker.setSetupOpen}
        hasComputers={picker.machines.length > 0}
        isRefreshing={picker.isRefreshingMachines}
        onRefresh={() => void picker.retryMachines()}
        anotherComputer={anotherComputer}
        onUseComputer={handleUseComputer}
      />
    </>
  );
}
