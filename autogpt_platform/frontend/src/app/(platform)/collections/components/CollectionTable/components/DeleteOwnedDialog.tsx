import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { rowText, type TableColumn } from "../helpers";
import type { useCollectionTable } from "../useCollectionTable";

interface Props {
  columns: TableColumn[];
  table: ReturnType<typeof useCollectionTable>;
}

/** Asks before a delete takes the rows that belong to the row with it. */
export function DeleteOwnedDialog({ columns, table }: Props) {
  const owned = table.owned;
  const label =
    (owned && columns[0] ? rowText(columns[0], owned.row) : "") || "this row";
  const message =
    owned?.children === 1
      ? "1 row belongs to it, and goes with it."
      : `${owned?.children} rows belong to it, and go with it.`;
  return (
    <Dialog
      controlled={{
        isOpen: owned !== null,
        set: (open) => {
          if (!open) table.dismissOwned();
        },
      }}
      styling={{ maxWidth: "28rem" }}
      title={`Delete ${label}?`}
    >
      <Dialog.Content>
        <div className="flex flex-col gap-3">
          <Text variant="body">{message}</Text>
          <div className="flex justify-end gap-2">
            <Button variant="secondary" onClick={table.dismissOwned}>
              Cancel
            </Button>
            <Button
              variant="destructive"
              loading={table.isSaving}
              onClick={() => owned && table.deleteRow(owned.row, true)}
            >
              Delete all
            </Button>
          </div>
        </div>
      </Dialog.Content>
    </Dialog>
  );
}
