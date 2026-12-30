import {
  getGetWorkspaceStorageUsageQueryKey,
  getListWorkspaceFoldersQueryKey,
} from "@/app/api/__generated__/endpoints/workspace/workspace";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";
import type { ChangeEvent } from "react";
import { useArtifactsFolders } from "../../useArtifactsFolders";
import { ARTIFACTS_LIST_QUERY_KEY } from "../../useArtifactsPage";
import { useFilesScope } from "../../useFilesScope";
import { uploadFiles } from "./helpers";

export function useNewMenu(selectedFolderId: string | null) {
  const queryClient = useQueryClient();
  const { toast } = useToast();
  const { organizationId, teamId } = useFilesScope();
  const { createFolder, isCreating } = useArtifactsFolders();
  const [isCreateOpen, setIsCreateOpen] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const isWorkspaceReady = useOrgTeamStore((state) => state.isLoaded);

  const upload = useMutation({
    // Read once, so a batch lands whole in the workspace it was started in.
    mutationFn: (files: File[]) =>
      uploadFiles(files, selectedFolderId, { organizationId, teamId }),
    onSuccess: ({ uploaded, leftAtRoot, failed }) => {
      if (uploaded > 0) {
        toast({
          title:
            uploaded === 1 ? "File uploaded" : `${uploaded} files uploaded`,
        });
      }
      if (leftAtRoot.length > 0) {
        toast({
          title: "Uploaded to the root instead",
          description: `${leftAtRoot.join(", ")} couldn't be moved into this folder.`,
        });
      }
      for (const failure of failed) {
        toast({
          title: `Failed to upload ${failure.name}`,
          description: failure.message,
          variant: "destructive",
        });
      }
    },
    onSettled: () => {
      queryClient.invalidateQueries({ queryKey: ARTIFACTS_LIST_QUERY_KEY });
      queryClient.invalidateQueries({
        queryKey: getListWorkspaceFoldersQueryKey(),
      });
      queryClient.invalidateQueries({
        queryKey: getGetWorkspaceStorageUsageQueryKey(),
      });
    },
  });

  function openFilePicker() {
    fileInputRef.current?.click();
  }

  function handleFilesSelected(event: ChangeEvent<HTMLInputElement>) {
    const files = Array.from(event.target.files ?? []);
    // Reset so picking the same file again still fires a change event.
    event.target.value = "";
    if (files.length === 0) return;
    upload.mutate(files);
  }

  function handleCreateFolder(values: { name: string }) {
    createFolder({ ...values, parentId: selectedFolderId })
      .then(() => setIsCreateOpen(false))
      .catch(() => {});
  }

  return {
    fileInputRef,
    isUploading: upload.isPending,
    // Before the workspace loads there is none to upload to yet.
    canUpload: isWorkspaceReady && !upload.isPending,
    openFilePicker,
    handleFilesSelected,
    isCreateOpen,
    setIsCreateOpen,
    isCreating,
    handleCreateFolder,
  };
}
