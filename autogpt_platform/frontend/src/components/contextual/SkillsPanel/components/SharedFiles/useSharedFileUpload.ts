import { getListCopilotSharedFilesQueryKey } from "@/app/api/__generated__/endpoints/skills/skills";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { usePutCopilotSharedFile } from "@/services/skills/scoped-mutations";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import {
  encodeSharedPath,
  errorMessage,
  isScript,
  toSharedPath,
} from "./helpers";

export function useSharedFileUpload() {
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const { mutateAsync: putFile } = usePutCopilotSharedFile();
  const [progress, setProgress] = useState<string | null>(null);

  async function uploadOne(file: File, path: string) {
    await putFile({
      path: encodeSharedPath(path),
      data: { file },
      params: { is_executable: await isScript(file) },
    });
  }

  // One at a time: the server takes a lock per save and refuses a second.
  async function upload(picked: File[]) {
    const files = picked.flatMap((file) => {
      const path = toSharedPath(file);
      return path ? [{ file, path }] : [];
    });
    const failures: string[] = [];
    for (const [index, { file, path }] of files.entries()) {
      setProgress(`Uploading ${index + 1} of ${files.length}`);
      try {
        await uploadOne(file, path);
      } catch (error) {
        failures.push(`${path}: ${errorMessage(error)}`);
      }
    }
    setProgress(null);
    report(files.length, failures);
    await queryClient.invalidateQueries({
      queryKey: getListCopilotSharedFilesQueryKey(),
    });
  }

  function report(total: number, failures: string[]) {
    if (total === 0) {
      toast({ title: "No files to upload" });
    } else if (failures.length === 0) {
      toast({ title: `Uploaded ${total} shared file(s)` });
    } else {
      toast({
        title: `${failures.length} of ${total} file(s) were not uploaded`,
        description: failures[0],
        variant: "destructive",
      });
    }
  }

  return { upload, progress };
}
