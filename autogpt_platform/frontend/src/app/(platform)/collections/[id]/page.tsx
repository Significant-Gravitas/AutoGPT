"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { Flag } from "@/services/feature-flags/use-get-flag";
import { withFeatureFlag } from "@/services/feature-flags/with-feature-flag";
import NextLink from "next/link";
import { useParams } from "next/navigation";
import { getExportCollectionUrl } from "@/app/api/__generated__/endpoints/collections/collections";
import type { CollectionInfo } from "@/app/api/__generated__/models/collectionInfo";
import { CollectionTable } from "../components/CollectionTable/CollectionTable";
import { FilterBar } from "../components/FilterBar/FilterBar";
import { ViewKind } from "../components/ViewKind/ViewKind";
import { ViewSection } from "../components/ViewSection/ViewSection";
import { ViewTabs } from "../components/ViewTabs/ViewTabs";
import { ImportCSV } from "../components/ImportCSV/ImportCSV";
import { RecomputingNote } from "../components/RecomputingNote";
import { columnsOf } from "../components/RowView/helpers";
import { chipColumn } from "../components/CollectionTable/helpers";
import { DeletedRowsPanel } from "./components/DeletedRowsPanel/DeletedRowsPanel";
import { FieldsPanel } from "./components/FieldsPanel/FieldsPanel";
import { HistoryPanel } from "./components/HistoryPanel/HistoryPanel";
import { RulesPanel } from "./components/RulesPanel/RulesPanel";
import { useCollectionQuery } from "./useCollectionQuery";
import { COLLECTIONS_LIST_HREF, useCollectionView } from "./useCollectionView";

function CollectionView() {
  const { id } = useParams<{ id: string }>();
  const query = useCollectionQuery(id);
  const view = useCollectionView(id, query.spec);
  const collection = view.collection;

  if (view.isMissing) {
    return (
      <main className="mx-auto flex w-full max-w-5xl flex-col gap-3 p-4 sm:p-6">
        <Text variant="h3" as="h1">
          This collection is no longer available
        </Text>
        <NextLink href={COLLECTIONS_LIST_HREF}>
          <Text variant="body" tone="secondary">
            Back to your collections
          </Text>
        </NextLink>
      </main>
    );
  }
  if (view.collectionError) {
    return (
      <main className="mx-auto w-full max-w-5xl p-4 sm:p-6">
        <ErrorCard
          responseError={view.collectionError}
          context="this collection"
          onRetry={view.retryCollection}
        />
      </main>
    );
  }
  if (view.isLoading || !collection) {
    return (
      <main className="mx-auto w-full max-w-5xl p-4 sm:p-6">
        <Skeleton className="h-64 w-full rounded-2xl" />
      </main>
    );
  }

  return (
    <main className="mx-auto flex w-full max-w-5xl flex-col gap-5 p-4 sm:p-6">
      <header className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex min-w-0 flex-col gap-1">
          <Text variant="h2" as="h1" className="break-words">
            {collection.name}
          </Text>
          <Text variant="small" tone="secondary">
            {collection.row_count?.toLocaleString("en-US")} rows ·{" "}
            {collection.fields.length} fields
            {collection.key_field
              ? ` · each row is named by ${collection.key_field}`
              : ""}
          </Text>
          {view.limits ? (
            <Text variant="small" tone="secondary">
              Holds up to {view.limits.rows.toLocaleString("en-US")} rows and{" "}
              {view.limits.fields} fields, {view.limits.row_bytes / 1024} KB a
              row, not counting formulas.
            </Text>
          ) : null}
        </div>
        <div className="flex flex-wrap gap-2">
          <ImportCSV
            collectionID={collection.id}
            collectionName={collection.name}
          />
          <Button
            size="small"
            variant="outline"
            onClick={() =>
              window.location.assign(
                `/api/proxy${getExportCollectionUrl(collection.id)}`,
              )
            }
          >
            Export CSV
          </Button>
          <Button
            size="small"
            variant="ghost"
            tone="quiet-danger"
            onClick={() => view.setConfirmingDelete(true)}
          >
            Delete collection
          </Button>
        </div>
      </header>
      {collection.recomputing ? <RecomputingNote /> : null}
      <CollectionRows collection={collection} query={query} view={view} />
      <DeletedRowsPanel
        collectionID={collection.id}
        kept={collection.deleted_rows ?? 0}
      />
      <FieldsPanel collectionID={collection.id} fields={collection.fields} />
      <RulesPanel
        collectionID={collection.id}
        zone={view.zone ?? null}
        dateFields={collection.fields
          .filter((field) => field.type === "date")
          .flatMap((field) => [field.name, ...(field.aliases ?? [])])}
      />
      <HistoryPanel
        collectionID={collection.id}
        columns={columnsOf(collection.fields, view.zone ?? null)}
      />
      <Dialog
        controlled={{
          isOpen: view.confirmingDelete,
          set: view.setConfirmingDelete,
        }}
        styling={{ maxWidth: "28rem" }}
        title={`Delete ${collection.name}?`}
      >
        <Dialog.Content>
          <div className="flex flex-col gap-3">
            <Text variant="body">
              Its {collection.row_count} rows go with it, and workflows that add
              rows to it will start a new, empty one.
            </Text>
            <Button
              variant="destructive"
              loading={view.isDeleting}
              onClick={view.deleteCollection}
            >
              Delete
            </Button>
          </div>
        </Dialog.Content>
      </Dialog>
    </main>
  );
}

function CollectionRows({
  collection,
  query,
  view,
}: {
  collection: CollectionInfo;
  query: ReturnType<typeof useCollectionQuery>;
  view: ReturnType<typeof useCollectionView>;
}) {
  const columns = columnsOf(collection.fields, view.zone ?? null);
  const hidden = query.spec.hidden ?? [];
  const shown = columns.filter((c) => !hidden.includes(c.field));
  const kind = query.spec.kind ?? "table";
  return (
    <section aria-label="Rows" className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <ViewTabs
          collectionID={collection.id}
          collectionName={collection.name}
          views={query.views}
          spec={query.spec}
          view={query.view}
          changed={query.changed}
          open={query.open}
        />
        <ViewKind columns={columns} spec={query.spec} onChange={query.update} />
      </div>
      <FilterBar
        collectionID={collection.id}
        columns={columns}
        spec={query.spec}
        onChange={query.update}
      />
      {kind !== "table" ? (
        <ViewSection collectionID={collection.id} spec={query.spec} />
      ) : view.rowsError ? (
        <ErrorCard
          responseError={view.rowsError}
          context="this collection's rows"
          onRetry={view.retryRows}
        />
      ) : (
        <CollectionTable
          // The chips belong to one field, so hiding that field starts them over.
          key={`${query.key}${chipColumn(shown)?.field ?? ""}`}
          collectionID={collection.id}
          columns={shown}
          rows={view.rows}
          total={view.total}
          nextCursor={view.nextCursor}
          waiting={view.waiting}
          filter={query.spec.conditions ?? []}
          sort={query.spec.sort ?? null}
          onSort={(sort) => query.update({ sort })}
          readOnly={false}
          selectable
          keyField={collection.key_field}
        />
      )}
    </section>
  );
}

export default withFeatureFlag(CollectionView, Flag.COLLECTIONS);
