import { useListCollectionRowRelated } from "@/app/api/__generated__/endpoints/collections/collections";
import type { RelatedRows } from "@/app/api/__generated__/models/relatedRows";
import { okData } from "@/app/api/helpers";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { fieldValue, type TableRow } from "../../CollectionTable/helpers";

interface Props {
  collectionID: string;
  rowID: string;
  related: RelatedRows;
  isAdding: boolean;
  onAdd(): void;
  onOpenRow(collectionID: string, rowID: string): void;
}

/** The rows of one collection that link to this row, the first 20. */
export function RelatedList({
  collectionID,
  rowID,
  related,
  isAdding,
  onAdd,
  onOpenRow,
}: Props) {
  const rows = useListCollectionRowRelated(
    collectionID,
    rowID,
    { linking: related.collection_id, field: related.field },
    { query: { select: okData } },
  );
  const found = rows.data?.rows ?? [];
  return (
    <section
      aria-label={`${related.collection_name} linking here`}
      className="flex flex-col gap-1.5"
    >
      <div className="flex items-center justify-between gap-2">
        <Text variant="small" weight="medium">
          {related.collection_name}{" "}
          <Text as="span" variant="small" tone="secondary" tabular>
            {related.count}
          </Text>
        </Text>
        <Button
          size="xs"
          shape="sharp"
          variant="ghost"
          loading={isAdding}
          aria-label={`Add to ${related.collection_name}`}
          onClick={onAdd}
        >
          Add
        </Button>
      </div>
      {rows.isLoading ? (
        <Skeleton className="h-5 w-40" />
      ) : rows.isError ? (
        <ErrorCard
          context={`the ${related.collection_name} rows linking here`}
          onRetry={() => void rows.refetch()}
        />
      ) : (
        <ul className="flex flex-col gap-0.5">
          {found.map((row) => (
            <li key={row.id}>
              <Button
                size="inline"
                variant="link"
                onClick={() => onOpenRow(related.collection_id, row.id)}
              >
                {relatedTitle(related, row)}
              </Button>
            </li>
          ))}
        </ul>
      )}
      {related.count > found.length && found.length ? (
        <Text variant="small" tone="secondary">
          {related.count - found.length} more
        </Text>
      ) : null}
    </section>
  );
}

function relatedTitle(related: RelatedRows, row: TableRow) {
  const value = related.title_field
    ? fieldValue(row, related.title_field)
    : null;
  return (typeof value === "string" && value) || row.key || "Untitled";
}
