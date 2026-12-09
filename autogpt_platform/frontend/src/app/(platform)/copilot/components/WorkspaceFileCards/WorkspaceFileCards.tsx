"use client";

import { Download01Icon } from "@hugeicons/core-free-icons";
import { useState } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import type { ContextPanelExpert } from "../../store";
import { DeleteFileDialog } from "../ContextPanel/components/FilesTab/components/DeleteFileDialog";
import { FileKindFilter } from "./components/FileKindFilter";
import { FilesEmptyState } from "./components/FilesEmptyState";
import { SessionActivityCard } from "./components/SessionActivityCard";
import { StackSection } from "./components/StackSection";
import { WorkspaceFilesContent } from "./components/WorkspaceFilesContent";
import { type FileKindFilterValue, matchesFileKind } from "./helpers";
import { useExpertDocuments } from "./useExpertDocuments";
import { useSessionActivity } from "./useSessionActivity";
import { useWorkspaceFileCards } from "./useWorkspaceFileCards";

const FILTER_THRESHOLD = 8;

interface Props {
  sessionId: string;
  expert?: ContextPanelExpert | null;
  /** False where the runs and schedules have a tab of their own. */
  showActivity?: boolean;
  /** Opens every file of the chat in a list of its own; without one, Show
   *  more expands the card in place. */
  onShowAllFiles?: () => void;
  /** The same for the expert's documents. */
  onShowAllDocuments?: () => void;
}

/** The chat's files, then the runs and schedules it set in motion — the
 *  files tab of the docked side panel. */
export function WorkspaceFileCards({
  sessionId,
  expert = null,
  showActivity = true,
  onShowAllFiles,
  onShowAllDocuments,
}: Props) {
  const {
    files,
    documentCount: sessionDocumentCount,
    isLoading,
    isError,
    retry,
    isDeleting,
    isZipping,
    pendingDelete,
    setPendingDelete,
    handleOpen,
    handleDownload,
    handleConfirmDelete,
    handleDownloadAll,
  } = useWorkspaceFileCards(sessionId);
  const {
    documents: expertDocuments,
    isLoading: isExpertDocumentsLoading,
    isError: isExpertDocumentsError,
  } = useExpertDocuments(expert?.id ?? null, sessionDocumentCount);

  // The files section only shows once there's something in it (or something
  // to report); a chat with nothing at all gets one empty state.
  const showFilesCard = isLoading || isError || files.length > 0;
  const { runs, schedules } = useSessionActivity(sessionId);
  const hasActivity = showActivity && (runs.length > 0 || schedules.length > 0);
  const hasExpertSection = Boolean(expert);

  const [kind, setKind] = useState<FileKindFilterValue>("all");
  const shownFiles = files.filter((file) =>
    matchesFileKind(file.item.mime_type, kind),
  );
  const shownExpertDocuments = expertDocuments.filter((file) =>
    matchesFileKind(file.item.mime_type, kind),
  );
  // A filter earns its row only once there is a list to cut down.
  const hasManyFiles =
    files.length + expertDocuments.length >= FILTER_THRESHOLD;

  return (
    <div className="flex flex-col gap-6">
      {!showFilesCard && !hasActivity && !hasExpertSection && (
        <FilesEmptyState />
      )}
      {hasManyFiles && <FileKindFilter value={kind} onChange={setKind} />}
      {showFilesCard && (
        <StackSection
          title="Files in this chat"
          count={shownFiles.length || undefined}
          action={
            files.length > 0 && (
              <Button
                variant="ghost"
                tone="quiet-subtle"
                size="icon-2xs"
                shape="soft"
                withTooltip={false}
                onClick={handleDownloadAll}
                loading={isZipping}
                aria-label="Download all"
              >
                <Icon icon={Download01Icon} size={14} />
              </Button>
            )
          }
        >
          <WorkspaceFilesContent
            files={shownFiles}
            isLoading={isLoading}
            isError={isError}
            isZipping={isZipping}
            onOpen={handleOpen}
            onDownload={handleDownload}
            onRequestDelete={setPendingDelete}
            onDownloadAll={handleDownloadAll}
            onRetry={retry}
            onShowAll={onShowAllFiles}
            emptyMessage={kind === "all" ? undefined : "No files of this kind."}
            showHeader={false}
            rowStyle="detailed"
          />
        </StackSection>
      )}
      {expert && (
        <StackSection title="Documents">
          <WorkspaceFilesContent
            files={shownExpertDocuments}
            isLoading={isExpertDocumentsLoading}
            isError={isExpertDocumentsError}
            isZipping={false}
            onOpen={handleOpen}
            onDownload={handleDownload}
            onRequestDelete={setPendingDelete}
            onDownloadAll={() => undefined}
            onShowAll={onShowAllDocuments}
            emptyMessage={
              kind === "all"
                ? `${expert.name} hasn't created any documents yet.`
                : "No documents of this kind."
            }
            showHeader={false}
            rowStyle="detailed"
          />
        </StackSection>
      )}
      {showActivity && <SessionActivityCard sessionId={sessionId} />}
      <DeleteFileDialog
        fileName={pendingDelete?.item.name ?? null}
        isDeleting={isDeleting}
        onConfirm={handleConfirmDelete}
        onCancel={() => setPendingDelete(null)}
      />
    </div>
  );
}
