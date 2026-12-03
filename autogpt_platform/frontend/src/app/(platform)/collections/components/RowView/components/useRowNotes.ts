import {
  useAddCollectionRowNote,
  useDeleteCollectionRowNote,
} from "@/app/api/__generated__/endpoints/collections/collections";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useState } from "react";

interface Args {
  collectionID: string;
  rowID: string;
  refresh(): Promise<unknown>;
}

export function useRowNotes({ collectionID, rowID, refresh }: Args) {
  const { toast } = useToast();
  const [draft, setDraft] = useState("");
  const mutation = {
    onSuccess: refresh,
    onError: () =>
      toast({ title: "Couldn't save the note", variant: "destructive" }),
  };
  const add = useAddCollectionRowNote({ mutation });
  const remove = useDeleteCollectionRowNote({ mutation });

  async function addNote() {
    const body = draft.trim();
    if (!body) return;
    try {
      await add.mutateAsync({
        collectionId: collectionID,
        rowId: rowID,
        data: { body },
      });
      setDraft("");
    } catch {
      // The toast has said so; the draft stays to try again.
    }
  }

  return {
    draft,
    setDraft,
    addNote,
    isAdding: add.isPending,
    deleteNote: (noteID: string) =>
      remove.mutate({
        collectionId: collectionID,
        rowId: rowID,
        noteId: noteID,
      }),
  };
}
