import type { DeletedRow } from "@/app/api/__generated__/models/deletedRow";
import { Button } from "@/components/atoms/Button/Button";
import { RelativeTime } from "@/components/atoms/RelativeTime/RelativeTime";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { writerLabel } from "../../../components/RowView/helpers";
import { useDeletedRowsPanel } from "./useDeletedRowsPanel";

interface Props {
  collectionID: string;
  /** How many deleted rows the collection keeps, from its info. */
  kept: number;
}

export function DeletedRowsPanel({ collectionID, kept }: Props) {
  const panel = useDeletedRowsPanel(collectionID, kept);
  if (kept === 0 || panel.total === 0) return null;
  return (
    <section aria-label="Deleted rows" className="flex flex-col gap-2">
      <Text variant="body" weight="medium" as="h2">
        Deleted rows ({panel.total.toLocaleString("en-US")})
      </Text>
      <Text variant="small" tone="secondary">
        A deleted row is kept for 30 days with the rows that went with it, and
        counts toward this collection&rsquo;s limit until then.
      </Text>
      <ul className="flex flex-col divide-y divide-separator rounded-xl bg-surface smooth-shadow-ring-sm">
        {panel.rows.map((row) => (
          <DeletedItem
            key={row.id}
            row={row}
            disabled={panel.isBusy}
            onRestore={() => panel.restore(row.id)}
            onForget={() => panel.setForgetting(row)}
          />
        ))}
      </ul>
      {panel.hasMore ? (
        <Button
          variant="outline"
          size="small"
          className="self-start"
          loading={panel.isLoadingMore}
          onClick={panel.loadMore}
        >
          Show more deleted rows
        </Button>
      ) : null}
      <Dialog
        controlled={{
          isOpen: panel.forgetting !== null,
          set: (open) => {
            if (!open) panel.setForgetting(null);
          },
        }}
        styling={{ maxWidth: "28rem" }}
        title={`Delete ${panel.forgetting?.title ?? "this row"} for good?`}
      >
        <Dialog.Content>
          <div className="flex flex-col gap-3">
            <Text variant="body">
              {forgetLine(panel.forgetting)} It can&rsquo;t be restored after
              this.
            </Text>
            <Button
              variant="destructive"
              loading={panel.isBusy}
              onClick={panel.forget}
            >
              Delete for good
            </Button>
          </div>
        </Dialog.Content>
      </Dialog>
    </section>
  );
}

interface ItemProps {
  row: DeletedRow;
  disabled: boolean;
  onRestore(): void;
  onForget(): void;
}

function DeletedItem({ row, disabled, onRestore, onForget }: ItemProps) {
  return (
    <li className="flex flex-wrap items-center justify-between gap-3 px-4 py-2.5">
      <div className="flex min-w-0 flex-col gap-0.5">
        <Text variant="body-sm" weight="medium" className="break-words">
          {row.title}
        </Text>
        <Text variant="small" tone="secondary">
          {writerLabel(row.deleted_by)} deleted it{" "}
          <RelativeTime date={row.deleted_at} />
          {row.with_rows
            ? `, with ${rowsOf(row.with_rows)} that belonged to it`
            : ""}
          . Kept until {keptUntil(row.expires_at)}.
        </Text>
      </div>
      <div className="flex gap-2">
        <Button
          size="small"
          variant="outline"
          disabled={disabled}
          onClick={onRestore}
          aria-label={`Restore ${row.title}`}
        >
          Restore
        </Button>
        <Button
          size="small"
          variant="ghost"
          tone="quiet-danger"
          disabled={disabled}
          onClick={onForget}
          aria-label={`Delete ${row.title} for good`}
        >
          Delete for good
        </Button>
      </div>
    </li>
  );
}

function forgetLine(row: DeletedRow | null) {
  if (!row?.with_rows) return "Its notes and history go with it.";
  return `The ${rowsOf(row.with_rows)} that belonged to it, and their notes and history, go with it.`;
}

function rowsOf(count: number) {
  return `${count} ${count === 1 ? "row" : "rows"}`;
}

function keptUntil(at: string | Date) {
  return new Date(at).toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
  });
}
