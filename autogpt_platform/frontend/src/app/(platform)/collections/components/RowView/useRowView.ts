import {
  useAddCollectionRow,
  useGetCollection,
  useGetCollectionRow,
} from "@/app/api/__generated__/endpoints/collections/collections";
import type { RelatedRows } from "@/app/api/__generated__/models/relatedRows";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { useState } from "react";
import { useRowWrites } from "../CollectionTable/useRowWrites";
import { useTakeBack } from "../TakeBack/useTakeBack";
import { columnsOf } from "./helpers";

interface Args {
  collectionID: string;
  rowID: string;
  /** Fields one link away its row buttons read ("company.domain"). */
  hops: string[];
  onOpenRow(collectionID: string, rowID: string): void;
}

export function useRowView({ collectionID, rowID, hops, onOpenRow }: Args) {
  const { toast } = useToast();
  const collection = useGetCollection(collectionID, {
    query: { retry: false, select: okData },
  });
  const detail = useGetCollectionRow(
    collectionID,
    rowID,
    { hops: hops.length ? hops : undefined },
    { query: { retry: false, select: okData } },
  );
  const writes = useRowWrites(collectionID);
  const takeBack = useTakeBack(collectionID);
  const add = useAddCollectionRow();
  // Busy until the new row opens: the POST alone settles before the refresh.
  const [isAdding, setIsAdding] = useState(false);
  const info = collection.data?.collection;
  const missing = [collection.error, detail.error].some(
    (error) => error instanceof ApiError && error.status === 404,
  );
  // Times show in the zone the server reads the owner's edits in.
  const columns = collection.data
    ? columnsOf(collection.data.collection.fields, collection.data.zone)
    : [];

  // A new row in the collection that links here, with the link to this row filled in.
  async function addRelated(related: RelatedRows) {
    setIsAdding(true);
    try {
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
    } finally {
      setIsAdding(false);
    }
  }

  return {
    collection: info,
    columns,
    detail: detail.data,
    isLoading: collection.isLoading || detail.isLoading,
    isMissing: missing,
    isError: !missing && (collection.isError || detail.isError),
    retry() {
      void collection.refetch();
      void detail.refetch();
    },
    writes,
    takeBack,
    addRelated,
    isAdding,
  };
}
