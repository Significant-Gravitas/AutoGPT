import { Text } from "@/components/atoms/Text/Text";
import type { TableColumn, TableRow } from "../../CollectionTable/helpers";
import { EditableCell } from "../../CollectionTable/components/EditableCell";
import type { useRowWrites } from "../../CollectionTable/useRowWrites";

interface Props {
  collectionID: string;
  row: TableRow;
  columns: TableColumn[];
  title: string;
  writes: ReturnType<typeof useRowWrites>;
}

export function RowFields({
  collectionID,
  row,
  columns,
  title,
  writes,
}: Props) {
  return (
    <dl className="flex flex-col gap-3">
      {columns.map((column) => (
        <div key={column.field} className="flex flex-col gap-1">
          <dt>
            <Text as="span" variant="small" weight="medium" tone="secondary">
              {column.field}
            </Text>
          </dt>
          <dd>
            <EditableCell
              column={column}
              row={row}
              rowLabel={title}
              readOnly={false}
              multiline
              collectionID={collectionID}
              onSave={(value) => writes.saveCell(row, column.field, value)}
              onAccept={() => writes.acceptPending(row, column.field)}
            />
          </dd>
        </div>
      ))}
    </dl>
  );
}
