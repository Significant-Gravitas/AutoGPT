"use client";

import { useState } from "react";
import { Text } from "@/components/atoms/Text/Text";
import { SearchInput } from "@/components/molecules/SearchInput/SearchInput";
import { DeleteFileDialog } from "../../ContextPanel/components/FilesTab/components/DeleteFileDialog";
import { WorkspaceFileRow } from "../../WorkspaceFileCards/components/WorkspaceFileRow";
import { useExpertDocuments } from "../../WorkspaceFileCards/useExpertDocuments";
import { useWorkspaceFileCards } from "../../WorkspaceFileCards/useWorkspaceFileCards";
import { PanelError } from "./PanelError";
import { PanelViewHeader } from "./PanelStack/PanelViewHeader";

interface Props {
  sessionId: string;
  /** Only what was made in this chat, those and what was uploaded, or every
   *  document the expert made in any chat. */
  scope: "created" | "all" | "documents";
  /** Whose documents to list; only read for the documents scope. */
  expertId?: string | null;
  onBack: () => void;
}

const TITLES = {
  created: "Files created",
  all: "Files in this chat",
  documents: "Documents",
};

/** Every file of this chat, opened from a tab's short list: searchable, and
 *  one step back to the tab. */
export function SessionFilesView({
  sessionId,
  scope,
  expertId = null,
  onBack,
}: Props) {
  const {
    files,
    createdFiles,
    documentCount,
    isError: isSessionError,
    retry,
    isDeleting,
    pendingDelete,
    setPendingDelete,
    handleOpen,
    handleDownload,
    handleConfirmDelete,
  } = useWorkspaceFileCards(sessionId);
  const expertDocuments = useExpertDocuments(
    scope === "documents" ? expertId : null,
    documentCount,
  );
  const [query, setQuery] = useState("");

  const title = TITLES[scope];
  const listed = {
    created: createdFiles,
    all: files,
    documents: expertDocuments.documents,
  }[scope];
  const isError =
    scope === "documents" ? expertDocuments.isError : isSessionError;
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
        <div className="overflow-hidden rounded-xl border border-border-base bg-surface p-1.5">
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
