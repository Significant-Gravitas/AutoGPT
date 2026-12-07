"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import {
  getListWorkspaceFilesQueryKey,
  useDeleteWorkspaceFile,
} from "@/app/api/__generated__/endpoints/workspace/workspace";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useCopilotUIStore } from "../../store";
import { downloadArtifact } from "../ArtifactPanel/downloadArtifact";
import {
  downloadFilesAsZip,
  fileItemToArtifactRef,
} from "../ContextPanel/components/FilesTab/helpers";
import {
  useSessionFiles,
  type SessionFile,
} from "../ContextPanel/components/FilesTab/useSessionFiles";

export function useWorkspaceFileCards(sessionId: string | null) {
  const queryClient = useQueryClient();
  const openArtifact = useCopilotUIStore((s) => s.openArtifact);
  // Session-scoped on purpose: the card is this chat's drawer — only files
  // uploaded to or created in this session. The artifacts side panel carries
  // the workspace-wide library.
  const { uploaded, generated, documentCount, isLoading, isError, refetch } =
    useSessionFiles(sessionId);
  const [pendingDelete, setPendingDelete] = useState<SessionFile | null>(null);
  const [isZipping, setIsZipping] = useState(false);

  const { mutateAsync: deleteFile, isPending: isDeleting } =
    useDeleteWorkspaceFile({
      mutation: {
        onSuccess: () => {
          // Prefix key: refreshes every files list (card, tabs, artifacts).
          queryClient.invalidateQueries({
            queryKey: getListWorkspaceFilesQueryKey(),
          });
          toast({ title: "File deleted", variant: "success" });
        },
        onError: () =>
          toast({ title: "Failed to delete file", variant: "destructive" }),
      },
    });

  const files = [...generated, ...uploaded];

  function handleOpen(file: SessionFile) {
    openArtifact(fileItemToArtifactRef(file.item));
  }

  function handleDownload(file: SessionFile) {
    downloadArtifact(fileItemToArtifactRef(file.item)).catch(() =>
      toast({ title: "Download failed", variant: "destructive" }),
    );
  }

  async function handleConfirmDelete() {
    if (!pendingDelete) return;
    try {
      await deleteFile({ fileId: pendingDelete.item.id });
    } catch {
      // onError already toasted; swallow so the dialog closes either way.
    }
    setPendingDelete(null);
  }

  async function handleDownloadAll() {
    if (files.length === 0) return;
    setIsZipping(true);
    try {
      const failed = await downloadFilesAsZip(
        files.map((f) => ({ id: f.item.id, name: f.item.name })),
      );
      if (failed.length > 0) {
        toast({
          title: `Downloaded ${files.length - failed.length} of ${files.length} files`,
          description: `Couldn't download: ${failed.join(", ")}`,
        });
      }
    } catch {
      toast({ title: "Download all failed", variant: "destructive" });
    }
    setIsZipping(false);
  }

  return {
    files,
    /** Only what was made in this chat, without the uploads. */
    createdFiles: generated,
    documentCount,
    isLoading,
    isError,
    retry: refetch,
    isDeleting,
    isZipping,
    pendingDelete,
    setPendingDelete,
    handleOpen,
    handleDownload,
    handleConfirmDelete,
    handleDownloadAll,
  };
}
