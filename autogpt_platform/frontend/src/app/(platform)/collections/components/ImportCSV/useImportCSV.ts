import {
  useImportCollectionCsv,
  usePreviewCollectionImport,
} from "@/app/api/__generated__/endpoints/collections/collections";
import type { FieldType } from "@/app/api/__generated__/models/fieldType";
import type { ImportPreview } from "@/app/api/__generated__/models/importPreview";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useQueryClient } from "@tanstack/react-query";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { NO_KEY, changedTypes, importToast, nameFromFile } from "./helpers";

interface Args {
  collectionID?: string;
  collectionName?: string;
}

export function useImportCSV({ collectionID, collectionName }: Args) {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<ImportPreview | null>(null);
  const [name, setName] = useState("");
  const [key, setKey] = useState(NO_KEY);
  const [types, setTypes] = useState<Record<string, FieldType>>({});
  const previewing = usePreviewCollectionImport();
  const importing = useImportCollectionCsv();
  const queryClient = useQueryClient();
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
    setFile(chosen);
    setName(nameFromFile(chosen.name));
    setKey(NO_KEY);
    setTypes({});
    try {
      const response = await previewing.mutateAsync({
        data: { file: chosen, collection_id: collectionID },
      });
      setPreview(okData(response) ?? null);
    } catch (error) {
      setFile(null);
      failed("Couldn't read that file", error);
    }
  }

  function close() {
    setFile(null);
    setPreview(null);
  }

  async function run() {
    if (!file || !preview) return;
    const settings = collectionID
      ? { collection_id: collectionID }
      : {
          name: name.trim(),
          key: key === NO_KEY ? null : key,
          columns: changedTypes(preview.columns, types),
        };
    try {
      const response = await importing.mutateAsync({
        data: { file, settings: JSON.stringify(settings) },
      });
      const result = okData(response);
      if (!result) return;
      toast(importToast(result, collectionName ?? result.collection.name));
      close();
      await queryClient.invalidateQueries({
        predicate: (query) =>
          String(query.queryKey[0]).startsWith("/api/collections"),
      });
      if (!collectionID) router.push(`/collections/${result.collection.id}`);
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
    setKey,
    typeOf: (column: string, guessed: FieldType) => types[column] ?? guessed,
    setType: (column: string, type: FieldType) =>
      setTypes((current) => ({ ...current, [column]: type })),
    choose,
    close,
    run,
  };
}
