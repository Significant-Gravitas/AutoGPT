import { getListCopilotSharedFilesQueryKey } from "@/app/api/__generated__/endpoints/skills/skills";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useDeleteCopilotSharedFile } from "@/services/skills/scoped-mutations";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { encodeSharedPath, errorMessage } from "./helpers";

export function useSharedFileRow(path: string) {
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const [isDeleteOpen, setIsDeleteOpen] = useState(false);
  const { mutateAsync: deleteFile, isPending: isDeleting } =
    useDeleteCopilotSharedFile();

  async function handleDelete() {
    try {
      await deleteFile({ path: encodeSharedPath(path) });
      toast({ title: `Deleted "${path}"` });
      await queryClient.invalidateQueries({
        queryKey: getListCopilotSharedFilesQueryKey(),
      });
    } catch (error) {
      // A file a skill still uses is refused; the message says which skills.
      toast({
        title: "Failed to delete file",
        description: errorMessage(error),
        variant: "destructive",
      });
    }
    setIsDeleteOpen(false);
  }

  return { isDeleteOpen, setIsDeleteOpen, isDeleting, handleDelete };
}
