"use client";

import { FilesArt } from "../../ContextPanel/components/PanelEmptyState/FilesArt";
import { PanelEmptyState } from "../../ContextPanel/components/PanelEmptyState/PanelEmptyState";

// Only Otto's chats reach this: an expert's chat always lists that expert's
// documents instead.
export function FilesEmptyState() {
  return (
    <PanelEmptyState
      art={<FilesArt />}
      title="No files yet"
      description="Files you attach and documents Otto creates in this chat will show up here."
    />
  );
}
