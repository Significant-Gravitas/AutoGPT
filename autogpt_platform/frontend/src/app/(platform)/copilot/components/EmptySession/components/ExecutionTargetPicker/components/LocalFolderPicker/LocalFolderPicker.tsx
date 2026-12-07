"use client";

import type { DirectoryEntry } from "@/app/api/__generated__/models/directoryEntry";
import type { ExecutorMachine } from "@/app/api/__generated__/models/executorMachine";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Switch } from "@/components/atoms/Switch/Switch";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import {
  ArrowLeft01Icon,
  ArrowRight01Icon,
  Folder01Icon,
  FolderAddIcon,
  Home01Icon,
  Alert02Icon,
} from "@hugeicons/core-free-icons";
import { useId } from "react";
import { LocalExecutorSetup } from "../LocalExecutorSetup/LocalExecutorSetup";
import { NewFolderRow } from "./components/NewFolderRow";
import { useLocalFolderPicker } from "./useLocalFolderPicker";
import { useNewFolder } from "./useNewFolder";

interface Props {
  isOpen: boolean;
  machines: ExecutorMachine[];
  selectedMachineID: string | null;
  selectedMachineLabel: string | null;
  isLoadingMachines: boolean;
  isMachinesError: boolean;
  isRefreshingMachines: boolean;
  onOpenChange: (open: boolean) => void;
  onRefreshMachines: () => void;
  onSelectDirectory: (
    machine: ExecutorMachine,
    browseID: string,
    directory: DirectoryEntry,
  ) => void;
  onStale: (message: string) => void;
}

export function LocalFolderPicker({
  isOpen,
  machines,
  selectedMachineID,
  selectedMachineLabel,
  isLoadingMachines,
  isMachinesError,
  isRefreshingMachines,
  onOpenChange,
  onRefreshMachines,
  onSelectDirectory,
  onStale,
}: Props) {
  const machine =
    machines.find((item) => item.machine_id === selectedMachineID) ?? null;
  const browser = useLocalFolderPicker({ isOpen, machine, onStale });
  const showHiddenID = useId();
  const newFolderID = useId();
  const showsFolders = !isLoadingMachines && !isMachinesError && !!machine;
  // Nothing is hidden at Computer, so the switch is off there, as it is
  // wherever no folder is open. It stays in the bar, which keeps its shape.
  const canSwitchHidden = !!browser.directory?.current;
  const computerName =
    machine?.display_name ?? selectedMachineLabel ?? "Your Computer";
  const newFolder = useNewFolder({
    machine,
    directory: browser.directory,
    isLoading: browser.isLoading || browser.isLoadingMore,
    hasError: !!browser.error,
    buttonID: newFolderID,
    onMade: browser.openDirectory,
    onStale: browser.startOver,
    onTimedOut: handleNewFolderTimedOut,
  });
  const canSelectDirectory =
    !!machine &&
    !!browser.directory?.current &&
    browser.directory.connection_id === machine.connection_id &&
    !browser.isLoading &&
    !browser.isLoadingMore &&
    !browser.error &&
    !isMachinesError &&
    !isLoadingMachines;

  function handleNewFolderTimedOut() {
    browser.startOverSaying(
      `${computerName} took too long to answer. The folder may have been made anyway, so look for it before trying again.`,
    );
  }

  function handleUseFolder() {
    if (!canSelectDirectory || !machine || !browser.directory?.current) return;
    onSelectDirectory(
      machine,
      browser.directory.browse_id,
      browser.directory.current,
    );
  }

  return (
    <Dialog
      title={`Choose a Folder on ${computerName}`}
      styling={{ maxWidth: "44rem", minWidth: "auto" }}
      controlled={{ isOpen, set: onOpenChange }}
    >
      <Dialog.Content>
        <div className="flex min-h-[24rem] flex-col gap-4">
          {isLoadingMachines ? (
            <div role="status" aria-live="polite" className="space-y-3">
              <span className="sr-only">Looking for connected computers…</span>
              <Skeleton className="h-11 w-full rounded-xl" />
              <Skeleton className="h-16 w-full rounded-xl" />
              <Skeleton className="h-16 w-full rounded-xl" />
            </div>
          ) : isMachinesError ? (
            <div
              role="alert"
              className="flex flex-col items-center gap-3 rounded-2xl border border-error/20 bg-error-surface p-6 text-center text-error-foreground"
            >
              <Icon icon={Alert02Icon} size={24} aria-hidden="true" />
              <Text variant="body" weight="medium" tone="inherit">
                Could Not Check Your Computers
              </Text>
              <Text variant="small" tone="inherit">
                Check your connection and try again.
              </Text>
              <Button
                type="button"
                variant="secondary"
                size="small"
                onClick={onRefreshMachines}
              >
                Retry
              </Button>
            </div>
          ) : !machine ? (
            <>
              <Text role="status" variant="body" tone="secondary">
                {computerName} is offline. Start it again on that computer, or
                choose another computer under Run on.
              </Text>
              <LocalExecutorSetup
                isRefreshing={isRefreshingMachines}
                onRefresh={onRefreshMachines}
              />
            </>
          ) : (
            <>
              <FolderPath
                history={browser.history}
                currentPath={browser.directory?.current?.path ?? null}
                canGoBack={
                  !!browser.directory &&
                  (!!browser.directory.current ||
                    browser.directory.parent_ref !== null)
                }
                onBack={browser.openParent}
                onOpenBreadcrumb={browser.openBreadcrumb}
              />

              {browser.notice ? (
                <Text role="status" variant="small" tone="warning">
                  {browser.notice}
                </Text>
              ) : null}

              {newFolder.needsUpdate ? (
                <Text role="status" variant="small" tone="warning">
                  AutoGPT on {computerName} needs an update before it can make
                  folders from here. Until then, make the folder on that
                  computer and it will show in this list.
                </Text>
              ) : null}

              <div
                aria-busy={browser.isLoading}
                className="flex max-h-[22rem] min-h-0 flex-1 flex-col overflow-hidden rounded-2xl border border-border-base bg-surface"
              >
                {newFolder.name !== null &&
                !browser.isLoading &&
                !browser.error ? (
                  <NewFolderRow
                    name={newFolder.name}
                    refusal={newFolder.refusal}
                    isMaking={newFolder.isMaking}
                    onNameChange={newFolder.setName}
                    onMake={newFolder.make}
                    onCancel={newFolder.cancel}
                  />
                ) : null}
                {browser.isLoading ? (
                  <div
                    role="status"
                    aria-live="polite"
                    className="flex flex-col gap-2 p-3"
                  >
                    <span className="sr-only">Loading folders…</span>
                    {Array.from({ length: 4 }, (_, index) => (
                      <Skeleton
                        key={index}
                        className="h-12 w-full rounded-xl"
                      />
                    ))}
                  </div>
                ) : browser.error ? (
                  <div
                    role="alert"
                    className="flex min-h-48 flex-col items-center justify-center gap-3 p-6 text-center"
                  >
                    <span className="flex text-warning-foreground">
                      <Icon icon={Alert02Icon} size={24} aria-hidden="true" />
                    </span>
                    <Text variant="small" weight="medium" tone="primary">
                      {browser.error}
                    </Text>
                    <Button
                      type="button"
                      variant="secondary"
                      size="small"
                      onClick={browser.retry}
                    >
                      Retry
                    </Button>
                  </div>
                ) : browser.folders.length === 0 &&
                  !browser.directory?.next_cursor ? (
                  <div
                    role="status"
                    className="flex min-h-48 items-center justify-center p-6 text-center text-body text-foreground-tertiary"
                  >
                    {(browser.directory?.entries.length ?? 0) === 0
                      ? "This folder has no subfolders."
                      : "This folder has only hidden folders."}
                  </div>
                ) : (
                  <ul
                    aria-label="Folders"
                    className="min-h-0 flex-1 overflow-y-auto p-2"
                  >
                    {browser.folders.map((entry) => (
                      <li key={entry.directory_ref}>
                        <button
                          type="button"
                          onClick={() => browser.openDirectory(entry)}
                          className="flex min-h-11 w-full min-w-0 items-center gap-3 rounded-xl px-3 py-2 text-left text-body text-foreground-emphasis outline-none hover:bg-surface-hover focus-visible:ring-2 focus-visible:ring-brand focus-visible:ring-offset-1"
                        >
                          <span className="flex shrink-0 text-brand">
                            <Icon
                              icon={Folder01Icon}
                              size={20}
                              aria-hidden="true"
                            />
                          </span>
                          <span className="min-w-0 flex-1 truncate">
                            {entry.name}
                          </span>
                          <span className="flex shrink-0 text-foreground-subtle">
                            <Icon
                              icon={ArrowRight01Icon}
                              size={16}
                              aria-hidden="true"
                            />
                          </span>
                        </button>
                      </li>
                    ))}
                    {browser.directory?.next_cursor ? (
                      <li className="flex justify-center p-2">
                        <Button
                          type="button"
                          variant="secondary"
                          size="small"
                          loading={browser.isLoadingMore}
                          onClick={() => void browser.loadMore()}
                        >
                          Load More Folders
                        </Button>
                      </li>
                    ) : null}
                  </ul>
                )}
              </div>

              {browser.directory?.truncated &&
              !browser.directory.next_cursor ? (
                <Text role="status" variant="small" tone="warning">
                  This folder is too large to show completely. Choose a visible
                  folder or narrow it on your computer.
                </Text>
              ) : null}
            </>
          )}
        </div>

        <Dialog.Footer className="flex-wrap items-center justify-between">
          {showsFolders ? (
            <div className="flex items-center gap-4">
              <Button
                id={newFolderID}
                type="button"
                variant="secondary"
                size="small"
                leadingIcon={FolderAddIcon}
                disabled={!newFolder.canStart}
                onClick={newFolder.start}
              >
                New Folder
              </Button>
              {browser.canShowHidden ? (
                <div className="flex items-center gap-2">
                  <Switch
                    id={showHiddenID}
                    checked={browser.showHidden}
                    disabled={!canSwitchHidden}
                    onCheckedChange={browser.setShowHidden}
                  />
                  <Text
                    as="label"
                    htmlFor={showHiddenID}
                    variant="small"
                    tone={canSwitchHidden ? "secondary" : "disabled"}
                  >
                    Show hidden folders
                  </Text>
                </div>
              ) : null}
            </div>
          ) : null}
          <div className="ml-auto flex items-center gap-4">
            <Button
              type="button"
              variant="secondary"
              size="small"
              onClick={() => onOpenChange(false)}
            >
              Cancel
            </Button>
            {machine ? (
              <Button
                type="button"
                variant="primary"
                size="small"
                disabled={!canSelectDirectory}
                onClick={handleUseFolder}
              >
                Use This Folder
              </Button>
            ) : null}
          </div>
        </Dialog.Footer>
      </Dialog.Content>
    </Dialog>
  );
}

interface FolderPathProps {
  history: DirectoryEntry[];
  currentPath: string | null;
  canGoBack: boolean;
  onBack: () => void;
  onOpenBreadcrumb: (index: number) => void;
}

function FolderPath({
  history,
  currentPath,
  canGoBack,
  onBack,
  onOpenBreadcrumb,
}: FolderPathProps) {
  return (
    <div className="flex min-w-0 flex-col gap-2">
      <div className="flex min-w-0 items-center gap-2">
        <button
          type="button"
          aria-label="Go to parent folder"
          disabled={!canGoBack}
          onClick={onBack}
          className="flex size-11 shrink-0 items-center justify-center rounded-xl border border-border-base text-foreground-body outline-none hover:bg-surface-hover focus-visible:ring-2 focus-visible:ring-brand disabled:cursor-not-allowed disabled:opacity-40"
        >
          <Icon icon={ArrowLeft01Icon} size={18} aria-hidden="true" />
        </button>
        <nav
          aria-label="Folder path"
          className="min-w-0 flex-1 overflow-x-auto"
        >
          <ol className="flex min-w-max items-center gap-1 text-body">
            <li>
              <button
                type="button"
                aria-label="Computer roots"
                onClick={() => onOpenBreadcrumb(-1)}
                className="flex min-h-11 items-center gap-1 rounded-lg px-2 text-foreground-secondary outline-none hover:bg-surface-hover focus-visible:ring-2 focus-visible:ring-brand"
              >
                <Icon icon={Home01Icon} size={16} aria-hidden="true" />
                Computer
              </button>
            </li>
            {history.map((item, index) => (
              <li key={item.directory_ref} className="flex items-center gap-1">
                <span className="flex text-foreground-subtle">
                  <Icon icon={ArrowRight01Icon} size={14} aria-hidden="true" />
                </span>
                <button
                  type="button"
                  aria-current={
                    index === history.length - 1 ? "location" : undefined
                  }
                  onClick={() => onOpenBreadcrumb(index)}
                  className="min-h-11 max-w-48 truncate rounded-lg px-2 text-foreground-body outline-none hover:bg-surface-hover focus-visible:ring-2 focus-visible:ring-brand"
                >
                  {item.name}
                </button>
              </li>
            ))}
          </ol>
        </nav>
      </div>
      {currentPath ? (
        <code
          translate="no"
          className="rounded-lg bg-surface-hover px-3 py-2 text-left text-caption break-all text-foreground-secondary"
        >
          {currentPath}
        </code>
      ) : null}
    </div>
  );
}
