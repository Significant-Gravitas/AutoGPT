import type { FileRef } from "./helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { uploadCollectionFileDirect } from "@/lib/direct-upload";
import { useEffect, useRef, useState } from "react";

interface Args {
  collectionID?: string;
  refs: FileRef[];
  onSave(value: unknown): Promise<boolean>;
}

export function useFileCell({ collectionID, refs, onSave }: Args) {
  const { toast } = useToast();
  const picker = useRef<HTMLInputElement>(null);
  const [uploading, setUploading] = useState(false);
  // A remove is built from the files shown, so the next write waits until the row refreshes.
  const [isWriting, setIsWriting] = useState(false);
  // An upload outlasts its render; save against the row as it is when it lands.
  const latest = useRef({ refs, onSave });
  useEffect(() => {
    latest.current = { refs, onSave };
  });

  async function add(files: FileList | null) {
    if (!collectionID || !files?.length) return;
    setUploading(true);
    try {
      const added = await uploadCollectionFileDirect(collectionID, files[0]);
      if (added.unfiled) {
        toast({
          title: "Added outside the collection's folder",
          description: added.unfiled,
        });
      }
      const now = latest.current;
      await now.onSave([...now.refs, added].map(asWrite));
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

  async function remove(ref: FileRef) {
    const kept = refs.filter((other) => other.file_id !== ref.file_id);
    setIsWriting(true);
    try {
      return await onSave(kept.length ? kept.map(asWrite) : null);
    } finally {
      setIsWriting(false);
    }
  }

  return { picker, uploading, isWriting, add, remove };
}

function asWrite(ref: FileRef) {
  return { file_id: ref.file_id };
}
