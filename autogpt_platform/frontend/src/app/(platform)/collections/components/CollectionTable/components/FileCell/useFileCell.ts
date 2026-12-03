import type { FileRef } from "@/app/api/__generated__/models/fileRef";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { uploadCollectionFileDirect } from "@/lib/direct-upload";
import { useRef, useState } from "react";

interface Args {
  collectionID?: string;
  refs: FileRef[];
  onSave(value: unknown): Promise<boolean>;
}

export function useFileCell({ collectionID, refs, onSave }: Args) {
  const { toast } = useToast();
  const picker = useRef<HTMLInputElement>(null);
  const [uploading, setUploading] = useState(false);

  async function add(files: FileList | null) {
    if (!collectionID || !files?.length) return;
    setUploading(true);
    try {
      const added = await uploadCollectionFileDirect(collectionID, files[0]);
      await onSave([...refs, added].map(asWrite));
    } catch (error) {
      toast({
        title: "That file couldn't be added",
        description: error instanceof Error ? error.message : undefined,
        variant: "destructive",
      });
    } finally {
      setUploading(false);
      if (picker.current) picker.current.value = "";
    }
  }

  function remove(ref: FileRef) {
    const kept = refs.filter((other) => other.file_id !== ref.file_id);
    return onSave(kept.length ? kept.map(asWrite) : null);
  }

  return { picker, uploading, add, remove };
}

function asWrite(ref: FileRef) {
  return { file_id: ref.file_id };
}
