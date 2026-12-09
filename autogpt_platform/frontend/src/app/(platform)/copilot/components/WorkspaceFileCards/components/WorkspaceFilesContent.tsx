"use client";

import { Download01Icon } from "@hugeicons/core-free-icons";
import { useState } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { PanelError } from "../../ChatSidePanel/components/PanelError";
import type { SessionFile } from "../../ContextPanel/components/FilesTab/useSessionFiles";
import { WorkspaceFileCard } from "./WorkspaceFileCard";
import { WorkspaceFileRow } from "./WorkspaceFileRow";

export interface WorkspaceFilesContentProps {
  files: SessionFile[];
  isLoading: boolean;
  isError: boolean;
  isZipping: boolean;
  onOpen: (file: SessionFile) => void;
  onDownload: (file: SessionFile) => void;
  onRequestDelete: (file: SessionFile) => void;
  onDownloadAll: () => void;
  /** Reads the list again after it failed to load. */
  onRetry?: () => unknown;
  /** Opens the whole list somewhere with room for it; without one, Show
   *  more expands the list in place. */
  onShowAll?: () => void;
  emptyMessage?: string;
  /** The floating stack hoists the title out of the card (see
   *  ``StackSection``); the popover keeps it inline. */
  showHeader?: boolean;
  /** ``detailed`` shows Files-page rows with a thumbnail, date and size. */
  rowStyle?: "compact" | "detailed";
}

export function WorkspaceFilesContent({
  files,
  isLoading,
  isError,
  isZipping,
  onOpen,
  onDownload,
  onRequestDelete,
  onDownloadAll,
  onRetry,
  onShowAll,
  emptyMessage,
  showHeader = true,
  rowStyle = "compact",
}: WorkspaceFilesContentProps) {
  return (
    <>
      {showHeader && (
        <div className="flex items-center justify-between gap-2 pb-1.5">
          <span className="text-body-md leading-inherit text-foreground-subtle">
            Files{files.length > 0 && ` (${files.length})`}
          </span>
          {files.length > 0 && (
            <Button
              variant="ghost"
              tone="quiet"
              size="icon-xs"
              shape="soft"
              withTooltip={false}
              onClick={onDownloadAll}
              loading={isZipping}
              aria-label="Download all"
            >
              <Icon icon={Download01Icon} size={15} />
            </Button>
          )}
        </div>
      )}
      <Body
        files={files}
        isLoading={isLoading}
        isError={isError}
        onOpen={onOpen}
        onDownload={onDownload}
        onRequestDelete={onRequestDelete}
        onRetry={onRetry}
        onShowAll={onShowAll}
        emptyMessage={emptyMessage}
        rowStyle={rowStyle}
      />
    </>
  );
}

interface BodyProps {
  files: SessionFile[];
  isLoading: boolean;
  isError: boolean;
  onOpen: (file: SessionFile) => void;
  onDownload: (file: SessionFile) => void;
  onRequestDelete: (file: SessionFile) => void;
  onRetry?: () => unknown;
  onShowAll?: () => void;
  emptyMessage?: string;
  rowStyle: "compact" | "detailed";
}

const COLLAPSED_FILE_COUNT = 5;

function Body({
  files,
  isLoading,
  isError,
  onOpen,
  onDownload,
  onRequestDelete,
  onRetry,
  onShowAll,
  emptyMessage,
  rowStyle,
}: BodyProps) {
  const [showAll, setShowAll] = useState(false);

  if (isLoading) {
    return (
      <div className="grid gap-2.5 px-2.5 py-1">
        <Skeleton variant="translucent" className="h-5 w-full rounded-lg" />
        <Skeleton variant="translucent" className="h-5 w-2/3 rounded-lg" />
      </div>
    );
  }

  if (isError && onRetry) {
    return (
      <PanelError
        message="Couldn't load files."
        onRetry={onRetry}
        layout="inline"
      />
    );
  }

  if (isError) {
    return (
      <p className="px-2.5 py-2 text-body-sm leading-inherit text-foreground-subtle">
        Failed to load files.
      </p>
    );
  }

  if (files.length === 0) {
    return (
      <p className="px-2.5 py-2 text-body-sm leading-inherit text-foreground-subtle">
        {emptyMessage ??
          "No files yet. Upload one or ask an expert to create something."}
      </p>
    );
  }

  const isExpanded = showAll && !onShowAll;
  const visibleFiles = isExpanded
    ? files
    : files.slice(0, COLLAPSED_FILE_COUNT);
  const hiddenCount = files.length - visibleFiles.length;

  return (
    <>
      {rowStyle === "detailed" ? (
        <div className="scrollbar-thin grid max-h-96 scrollbar-thumb-surface-active scrollbar-track-transparent overflow-y-auto">
          {visibleFiles.map((file) => (
            <WorkspaceFileRow
              key={file.item.id}
              file={file}
              onOpen={onOpen}
              onDownload={onDownload}
              onRequestDelete={onRequestDelete}
            />
          ))}
        </div>
      ) : (
        // Rows bleed their hover highlight past the text with negative
        // margins, so the scroller widens to match — otherwise it clips them.
        <div className="-mx-2.5 scrollbar-thin grid max-h-72 scrollbar-thumb-surface-active scrollbar-track-transparent gap-0.5 overflow-y-auto px-2.5">
          {visibleFiles.map((file) => (
            <WorkspaceFileCard
              key={file.item.id}
              file={file}
              onOpen={onOpen}
              onDownload={onDownload}
              onRequestDelete={onRequestDelete}
            />
          ))}
        </div>
      )}
      {files.length > COLLAPSED_FILE_COUNT && (
        <button
          type="button"
          onClick={onShowAll ?? (() => setShowAll(!showAll))}
          className="w-full py-2 text-center text-body-sm leading-inherit text-foreground-tertiary transition-colors hover:text-foreground-emphasis"
        >
          {isExpanded ? "Show less" : `Show more (${hiddenCount})`}
        </button>
      )}
    </>
  );
}
