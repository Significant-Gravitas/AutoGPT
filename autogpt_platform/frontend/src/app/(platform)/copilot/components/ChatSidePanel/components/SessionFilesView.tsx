"use client";

import { useState } from "react";
import { Text } from "@/components/atoms/Text/Text";
import { SearchInput } from "@/components/molecules/SearchInput/SearchInput";
import { DeleteFileDialog } from "../../ContextPanel/components/FilesTab/components/DeleteFileDialog";
import { WorkspaceFileRow } from "../../WorkspaceFileCards/components/WorkspaceFileRow";
import { useWorkspaceFileCards } from "../../WorkspaceFileCards/useWorkspaceFileCards";
import { PanelError } from "./PanelError";
import { PanelViewHeader } from "./PanelStack/PanelViewHeader";

interface Props {
  sessionId: string;
  /** Only what Otto made in this chat, or those and what was uploaded. */
  scope: "created" | "all";
  onBack: () => void;
}

const TITLES = { created: "Files created", all: "Files in this chat" };

/** Every file of this chat, opened from a tab's short list: searchable, and
 *  one step back to the tab. */
export function SessionFilesView({ sessionId, scope, onBack }: Props) {
  const {
    files,
    createdFiles,
    isError,
    retry,
    isDeleting,
    pendingDelete,
    setPendingDelete,
    handleOpen,
    handleDownload,
    handleConfirmDelete,
  } = useWorkspaceFileCards(sessionId);
  const [query, setQuery] = useState("");

  const title = TITLES[scope];
  const listed = scope === "created" ? createdFiles : files;
  const needle = query.trim().toLowerCase();
  const shown = listed.filter(
    (file) => !needle || file.item.name.toLowerCase().includes(needle),
  );
  const count = needle ? `${shown.length} of ${listed.length}` : listed.length;

  if (isError) {
    return (
      <div className="flex flex-col gap-3 pt-2">
        <PanelViewHeader title={title} onBack={onBack} />
        <PanelError message="Couldn't load files." onRetry={retry} />
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-3 pt-2">
      <PanelViewHeader title={title} count={count} onBack={onBack} />
      <SearchInput
        value={query}
        onChange={setQuery}
        placeholder="Search files"
        size="small"
      />
      {shown.length === 0 ? (
        <Text variant="body" tone="muted" className="px-1 py-6 text-center">
          {needle ? `Nothing matches "${query.trim()}".` : "Nothing here yet."}
        </Text>
      ) : (
        <div className="overflow-hidden rounded-2xl border border-border-base bg-surface p-1.5">
          {shown.map((file) => (
            <WorkspaceFileRow
              key={file.item.id}
              file={file}
              onOpen={handleOpen}
              onDownload={handleDownload}
              onRequestDelete={setPendingDelete}
            />
          ))}
        </div>
      )}
      <DeleteFileDialog
        fileName={pendingDelete?.item.name ?? null}
        isDeleting={isDeleting}
        onConfirm={handleConfirmDelete}
        onCancel={() => setPendingDelete(null)}
      />
    </div>
  );
}
