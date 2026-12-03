import {
  useAddCollectionRow,
  useGetCollection,
  useGetCollectionRow,
} from "@/app/api/__generated__/endpoints/collections/collections";
import type { RelatedRows } from "@/app/api/__generated__/models/relatedRows";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useRowWrites } from "../CollectionTable/useRowWrites";
import { useTakeBack } from "../TakeBack/useTakeBack";
import { columnsOf } from "./helpers";

interface Args {
  collectionID: string;
  rowID: string;
  onOpenRow(collectionID: string, rowID: string): void;
}

export function useRowView({ collectionID, rowID, onOpenRow }: Args) {
  const { toast } = useToast();
  const collection = useGetCollection(collectionID, {
    query: { retry: false, select: okData },
  });
  const detail = useGetCollectionRow(collectionID, rowID, {
    query: { retry: false, select: okData },
  });
  const writes = useRowWrites(collectionID);
  const takeBack = useTakeBack(collectionID);
  const add = useAddCollectionRow();
  const info = collection.data?.collection;
  const columns = info ? columnsOf(info.fields) : [];

  // A new row in the collection that links here, with the link to this row filled in.
  async function addRelated(related: RelatedRows) {
    const target = await add
      .mutateAsync({
        collectionId: related.collection_id,
        data: { values: { [related.field]: rowID } },
      })
      .catch(() => null);
    const created = target ? okData(target) : undefined;
    if (!created) {
      toast({ title: "Couldn't add the row", variant: "destructive" });
      return;
    }
    await writes.refresh();
    onOpenRow(related.collection_id, created.id);
  }

  return {
    collection: info,
    columns,
    detail: detail.data,
    isLoading: collection.isLoading || detail.isLoading,
    isMissing: collection.isError || detail.isError,
    writes,
    takeBack,
    addRelated,
    isAdding: add.isPending,
  };
}
