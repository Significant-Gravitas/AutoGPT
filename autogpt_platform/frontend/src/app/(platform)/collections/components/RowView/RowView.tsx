"use client";

import type { PageButton } from "@/app/api/__generated__/models/pageButton";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { RowButtons } from "../RowButtons/RowButtons";
import { hopPaths } from "../RowButtons/helpers";
import type { useRowButtons } from "../RowButtons/useRowButtons";
import { RelatedList } from "./components/RelatedList";
import { RowFields } from "./components/RowFields";
import { RowHistory } from "./components/RowHistory";
import { RowNotes } from "./components/RowNotes";
import { rowTitle } from "./helpers";
import { useRowView } from "./useRowView";

interface Props {
  collectionID: string;
  rowID: string;
  /** The row buttons of the section the row was opened from. */
  buttons?: PageButton[];
  runs?: ReturnType<typeof useRowButtons>;
  onOpenRow(collectionID: string, rowID: string): void;
}

export function RowView({
  collectionID,
  rowID,
  buttons = [],
  runs,
  onOpenRow,
}: Props) {
  const view = useRowView({
    collectionID,
    rowID,
    hops: hopPaths(buttons),
    onOpenRow,
  });
  const { collection, detail } = view;

  if (view.isMissing) {
    return (
      <Text variant="body" tone="secondary">
        This row is no longer in the collection.
      </Text>
    );
  }
  if (view.isError) {
    return <ErrorCard context="this row" onRetry={view.retry} />;
  }
  if (view.isLoading || !collection || !detail) {
    return <Skeleton className="h-64 w-full rounded-xl" />;
  }

  const title = rowTitle(collection, view.columns, detail.row);
  return (
    <article className="flex flex-col gap-5">
      <header className="flex flex-col gap-1">
        <Text variant="small" tone="secondary">
          {collection.name}
        </Text>
        <Text variant="h4" as="h2" className="break-words">
          {title}
        </Text>
        {runs ? (
          <RowButtons
            buttons={buttons}
            row={detail.row}
            rowLabel={title}
            actions={runs}
          />
        ) : null}
      </header>
      <RowFields
        collectionID={collectionID}
        row={detail.row}
        columns={view.columns}
        title={title}
        writes={view.writes}
      />
      {detail.related?.length ? (
        <section aria-label="Linking here" className="flex flex-col gap-3">
          <Text variant="body" weight="medium">
            Linking here
          </Text>
          {detail.related.map((related) => (
            <RelatedList
              key={`${related.collection_id}:${related.field}`}
              collectionID={collectionID}
              rowID={rowID}
              related={related}
              isAdding={view.isAdding}
              onAdd={() => view.addRelated(related)}
              onOpenRow={onOpenRow}
            />
          ))}
        </section>
      ) : null}
      <RowNotes
        collectionID={collectionID}
        rowID={rowID}
        notes={detail.notes ?? []}
        refresh={view.writes.refresh}
      />
      <RowHistory
        changes={detail.history ?? []}
        columns={view.columns}
        onPutBack={view.takeBack.putBackChange}
        busy={view.takeBack.isBusy}
      />
    </article>
  );
}
