"use client";

import { Text } from "@/components/atoms/Text/Text";
import { Icon } from "@/components/atoms/Icon/Icon";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/molecules/Popover/Popover";
import { Button } from "@/components/atoms/Button/Button";
import { toast } from "@/components/molecules/Toast/use-toast";
import { ComputerIcon, FolderAddIcon } from "@hugeicons/core-free-icons";
import { MAX_CHAT_FOLDERS } from "../../store";
import { LocalFolderPicker } from "../EmptySession/components/ExecutionTargetPicker/components/LocalFolderPicker/LocalFolderPicker";
import { useLocalPCExecutor } from "../../hooks/useLocalPCExecutor";
import type { LocalProjectSnapshot } from "@/app/api/__generated__/models/localProjectSnapshot";
import { useState } from "react";
import {
  draftFromFolders,
  type ProjectDraft,
  inputFromDraft,
  missingFoldersText,
} from "../Projects/helpers";
import { ProjectEditorDialog } from "../Projects/ProjectEditorDialog";
import { useLocalProjects } from "../Projects/useLocalProjects";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { useChatFolders } from "./useChatFolders";

const PLATFORM_DISPLAY: Record<string, string> = {
  darwin: "macOS",
  linux: "Linux",
  windows: "Windows",
  wsl2: "Windows (WSL2)",
};

interface Props {
  sessionID: string | null;
  machineID?: string | null;
  allowedRoot?: string | null;
  // Every folder of the chat, the first one first.
  folders?: { folder_id: string; allowed_root: string }[];
  // The saved project this chat started from, if it did.
  project?: LocalProjectSnapshot | null;
}

export function LocalPCBadge({
  sessionID,
  machineID,
  allowedRoot,
  folders = [],
  project = null,
}: Props) {
  const chatFolders = useChatFolders({ sessionID, machineID });
  const projects = useLocalProjects(false);
  const isProjectsEnabled = useGetFlag(Flag.LOCAL_PC_PROJECTS);
  // The draft is captured when the editor opens, so folders refreshing behind
  // it (a removal finishing) never reset what the person has typed.
  const [projectDraft, setProjectDraft] = useState<ProjectDraft | null>(null);
  const missingText = missingFoldersText(project?.missing_folders);
  const {
    data: executor,
    isError,
    isLoading,
    isSuccess,
    isTurnedOff,
  } = useLocalPCExecutor(sessionID);

  const connected = isSuccess && executor?.kind === "shim";
  const refusal = isSuccess ? executor?.organization_refusal : null;
  const isOffInOrganization = refusal?.refuses === "computers";
  const canAddFolder =
    connected &&
    !!sessionID &&
    !!machineID &&
    folders.length < MAX_CHAT_FOLDERS;
  const platformLabel = executor?.platform
    ? (PLATFORM_DISPLAY[executor.platform] ?? executor.platform)
    : "unknown platform";
  const label = isTurnedOff
    ? "Local PC is off"
    : isLoading
      ? "Checking Local PC…"
      : isError
        ? "Local PC status unavailable"
        : isOffInOrganization
          ? `Local PC is off in ${refusal.organization}`
          : connected
            ? `Local PC connected: ${platformLabel}${executor?.arch ? ` ${executor.arch}` : ""}`
            : sessionID
              ? "Local PC disconnected"
              : "Local PC";

  // Where Otto asks on a card in the chat, this is nobody's answer, and where
  // the organization keeps him off the screen, nobody's to give.
  const consent =
    refusal || executor?.computer_use_asks_on_a_card
      ? null
      : executor?.computer_use_consent;
  const consentLabel =
    consent === "approved"
      ? "Computer control allowed for this session"
      : consent === "denied"
        ? "Computer control denied for this session"
        : consent === "pending"
          ? "Computer control awaiting your decision"
          : null;

  return (
    <>
      <Popover>
        <PopoverTrigger asChild>
          <button
            type="button"
            aria-label={`${label}. Open Local PC details`}
            aria-live="polite"
            className={
              connected
                ? "inline-flex min-h-11 max-w-full items-center gap-1.5 rounded-pill border border-success/40 bg-success-surface px-2.5 py-1 text-left text-success-foreground outline-none focus-visible:ring-2 focus-visible:ring-focus focus-visible:ring-offset-2"
                : "inline-flex min-h-11 max-w-full items-center gap-1.5 rounded-pill border border-warning-border bg-warning-surface px-2.5 py-1 text-left text-warning-foreground outline-none focus-visible:ring-2 focus-visible:ring-focus focus-visible:ring-offset-2"
            }
          >
            <Icon
              icon={ComputerIcon}
              className="h-3.5 w-3.5 shrink-0"
              aria-hidden="true"
            />
            <Text
              variant="small"
              weight="medium"
              leading="4"
              className="min-w-0 break-words"
            >
              {label}
            </Text>
          </button>
        </PopoverTrigger>
        <PopoverContent
          side="bottom"
          sideOffset={6}
          align="start"
          className="w-[min(24rem,calc(100vw-2rem))]"
        >
          <div className="flex min-w-0 flex-col gap-2 text-body">
            {connected ? (
              <>
                <div>
                  Files and commands route to{" "}
                  <span className="font-mono">autogpt-local-executor</span> on
                  your machine.
                </div>
                {executor?.capabilities?.includes("shell") ? (
                  <div className="text-caption text-foreground-secondary">
                    Shell commands are not limited{" "}
                    {folders.length > 1
                      ? "to these folders"
                      : "by that file root"}{" "}
                    and run with your full user-level permissions.
                  </div>
                ) : null}
                {executor?.machine_id ? (
                  <div className="text-caption break-all text-foreground-secondary">
                    machine {executor.machine_id.slice(0, 12)}
                  </div>
                ) : null}
                {executor?.computer_use_driver ? (
                  <div className="text-caption break-words text-foreground-secondary">
                    computer use: {executor.computer_use_driver},{" "}
                    {executor.computer_use_tools?.length ?? 0} tools
                  </div>
                ) : null}
                {consentLabel ? (
                  <div className="text-caption text-foreground-secondary">
                    {consentLabel}
                  </div>
                ) : null}
                <div className="text-caption text-foreground-secondary">
                  Review with{" "}
                  <span className="font-mono">autogpt-shim audit tail</span>
                </div>
              </>
            ) : (
              <div>
                {isTurnedOff
                  ? "Local PC is turned off for your account, so this chat can't reach your computer."
                  : isLoading
                    ? "Checking whether your local executor is connected."
                    : isError
                      ? "The local executor status could not be loaded. It will retry automatically."
                      : isOffInOrganization
                        ? refusal.message
                        : "The Local PC selected for this chat is offline. Restart autogpt-shim on that computer to reconnect."}
              </div>
            )}
            {refusal?.refuses === "screens" ? (
              <div>{refusal.message}</div>
            ) : null}

            {folders.length > 1 ? (
              <div className="flex flex-col gap-1">
                <div>Folders (the first is where commands start):</div>
                {folders.map((folder) => (
                  <div
                    key={folder.folder_id}
                    className="flex min-w-0 items-center gap-1"
                  >
                    <span className="min-w-0 font-mono break-all">
                      {folder.allowed_root}
                    </span>
                    {folder.folder_id !== "f0" ? (
                      <Button
                        type="button"
                        variant="ghost"
                        size="small"
                        tone="quiet"
                        disabled={chatFolders.isBusy}
                        aria-label={`Remove folder ${folder.allowed_root}`}
                        onClick={() =>
                          void chatFolders.removeFolder(folder.folder_id)
                        }
                      >
                        Remove
                      </Button>
                    ) : null}
                  </div>
                ))}
              </div>
            ) : executor?.allowed_root || allowedRoot ? (
              <div>
                File root (<span className="font-mono">FILE_*</span> only):{" "}
                <span className="font-mono break-all">
                  {executor?.allowed_root ?? allowedRoot}
                </span>
              </div>
            ) : null}

            {project ? (
              <div className="flex flex-col gap-1">
                <div>
                  Project: <span className="font-medium">{project.name}</span>
                </div>
                {missingText ? (
                  <div
                    role="alert"
                    className="text-caption break-words text-warning-foreground"
                  >
                    {missingText}. The chat started with the rest.
                  </div>
                ) : null}
              </div>
            ) : machineID && isProjectsEnabled ? (
              <Button
                type="button"
                variant="secondary"
                size="small"
                leadingIcon={FolderAddIcon}
                disabled={chatFolders.isBusy}
                onClick={() =>
                  setProjectDraft(
                    draftFromFolders(
                      machineID,
                      folders.length
                        ? folders.map((folder) => folder.allowed_root)
                        : allowedRoot
                          ? [allowedRoot]
                          : [],
                    ),
                  )
                }
              >
                Save these folders as a project
              </Button>
            ) : null}

            {canAddFolder ? (
              <Button
                type="button"
                variant="secondary"
                size="small"
                leadingIcon={FolderAddIcon}
                disabled={chatFolders.isBusy}
                onClick={() => chatFolders.setPickerOpen(true)}
              >
                Add a folder
              </Button>
            ) : null}

            {!connected && machineID ? (
              <div className="text-caption break-all text-foreground-secondary">
                machine {machineID.slice(0, 12)}
              </div>
            ) : null}
          </div>
        </PopoverContent>
      </Popover>
      {projectDraft && machineID ? (
        <ProjectEditorDialog
          isOpen
          title="Save as a project"
          initial={projectDraft}
          machines={chatFolders.machines}
          isMachineLocked
          isSaving={projects.isBusy}
          onOpenChange={(open) => {
            if (!open) setProjectDraft(null);
          }}
          onSave={(draft) =>
            void projects.createProject(inputFromDraft(draft)).then((saved) => {
              if (!saved) return;
              setProjectDraft(null);
              toast({
                title: "Project saved",
                description: "Pick it when you start a new chat.",
              });
            })
          }
        />
      ) : null}
      <LocalFolderPicker
        isOpen={chatFolders.isPickerOpen}
        machines={chatFolders.machines}
        selectedMachineID={machineID ?? null}
        selectedMachineLabel={null}
        refusal={chatFolders.refusal}
        isLoadingMachines={chatFolders.isLoadingMachines}
        isMachinesError={chatFolders.isMachinesError}
        isRefreshingMachines={chatFolders.isRefreshingMachines}
        onOpenChange={chatFolders.setPickerOpen}
        onRefreshMachines={() => void chatFolders.retryMachines()}
        onSelectDirectory={(machine, browseID, directory) =>
          void chatFolders.addFolder(machine, browseID, directory)
        }
        onStale={(message) => {
          chatFolders.setPickerOpen(false);
          toast({
            variant: "destructive",
            title: "Could not add the folder",
            description: message,
          });
        }}
      />
    </>
  );
}
