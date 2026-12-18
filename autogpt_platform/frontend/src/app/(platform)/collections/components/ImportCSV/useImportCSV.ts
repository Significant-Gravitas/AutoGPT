import type { FieldType } from "@/app/api/__generated__/models/fieldType";
import type { ImportPreview } from "@/app/api/__generated__/models/importPreview";
import { useToast } from "@/components/molecules/Toast/use-toast";
import {
  importCollectionCSVDirect,
  previewCollectionImportDirect,
} from "@/lib/direct-upload";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useRouter } from "next/navigation";
import { useRef, useState } from "react";
import {
  NO_KEY,
  changedTypes,
  importToast,
  keyOptions,
  nameFromFile,
  pickedType,
} from "./helpers";

interface Args {
  collectionID?: string;
  collectionName?: string;
}

export function useImportCSV({ collectionID, collectionName }: Args) {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<ImportPreview | null>(null);
  const [name, setName] = useState("");
  const [pickedKey, setKey] = useState(NO_KEY);
  const [types, setTypes] = useState<Record<string, FieldType>>({});
  // A preview answers for the file still open, never one closed or replaced since.
  const showing = useRef<File | null>(null);
  // Straight to the backend, past the proxy's body size and response time limits.
  const previewing = useMutation({
    mutationFn: (chosen: File) =>
      previewCollectionImportDirect(chosen, collectionID),
  });
  const importing = useMutation({
    mutationFn: (args: { file: File; settings: string }) =>
      importCollectionCSVDirect(args.file, args.settings),
  });
  const queryClient = useQueryClient();
  const keys = preview ? keyOptions(preview, types) : [];
  // A key whose column was changed to a type that can't be one is dropped.
  const key = keys.includes(pickedKey) ? pickedKey : NO_KEY;
  const router = useRouter();
  const { toast } = useToast();

  function failed(title: string, error: unknown) {
    toast({
      title,
      description: error instanceof Error ? error.message : undefined,
      variant: "destructive",
    });
  }

  async function choose(chosen: File | undefined) {
    if (!chosen) return;
    showing.current = chosen;
    setFile(chosen);
    setPreview(null);
    setName(nameFromFile(chosen.name));
    setKey(NO_KEY);
    setTypes({});
    try {
      const answer = await previewing.mutateAsync(chosen);
      if (showing.current === chosen) setPreview(answer);
    } catch (error) {
      if (showing.current !== chosen) return;
      setFile(null);
      failed("Couldn't read that file", error);
    }
  }

  function close() {
    showing.current = null;
    setFile(null);
    setPreview(null);
  }

  async function run() {
    if (!file || !preview) return;
    const columns = changedTypes(preview.columns, types);
    const settings = collectionID
      ? { collection_id: collectionID, columns }
      : { name: name.trim(), key: key === NO_KEY ? null : key, columns };
    try {
      const result = await importing.mutateAsync({
        file,
        settings: JSON.stringify(settings),
      });
      toast(importToast(result, collectionName ?? result.collection.name));
      // A file chosen while this one imported stays open.
      const current = showing.current === file;
      if (current) close();
      await queryClient.invalidateQueries({
        predicate: (query) => {
          const key = String(query.queryKey[0]);
          return (
            key.startsWith("/api/pages") || key.startsWith("/api/collections")
          );
        },
      });
      if (!collectionID && current && showing.current === null) {
        router.push(`/collections/${result.collection.id}`);
      }
    } catch (error) {
      failed("Couldn't import that file", error);
    }
  }

  return {
    file,
    preview,
    isOpen: Boolean(file),
    isPreviewing: previewing.isPending,
    isImporting: importing.isPending,
    name,
    setName,
    key,
    keyOptions: keys,
    setKey,
    typeOf: (column: string, guessed: FieldType) =>
      pickedType(types, column) ?? guessed,
    setType: (column: string, type: FieldType) =>
      setTypes((current) => ({ ...current, [column]: type })),
    choose,
    close,
    run,
  };
}
