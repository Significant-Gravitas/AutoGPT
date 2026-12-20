import { Text } from "@/components/atoms/Text/Text";
import { useState } from "react";
import { EditableCell } from "../../CollectionTable/components/EditableCell";
import { HeldValue } from "../../CollectionTable/components/HeldValue/HeldValue";
import {
  chosenText,
  focusControl,
  heldOf,
} from "../../CollectionTable/components/HeldValue/helpers";
import type { TableColumn, TableRow } from "../../CollectionTable/helpers";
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
  const [announcement, setAnnouncement] = useState("");

  async function choose(column: TableColumn, use: boolean) {
    const held = heldOf(column, row);
    const write = use ? writes.acceptPending : writes.keepMine;
    const landed = await write(row, column.field);
    if (landed && held) {
      setAnnouncement(chosenText(held, `${column.field} of ${title}`, use));
    }
    return landed;
  }

  return (
    <>
      <dl className="flex flex-col gap-3">
        {columns.map((column) => {
          const held = heldOf(column, row);
          const id = `row-field-${column.field}`;
          return (
            <div key={column.field} className="flex flex-col gap-1">
              {/* The label line is always one line high, whatever the value below. */}
              <dt className="flex min-h-5 items-center gap-2">
                <Text
                  as="span"
                  variant="small"
                  weight="medium"
                  tone="secondary"
                >
                  {column.field}
                </Text>
                {held ? (
                  <HeldValue
                    held={held}
                    field={column.field}
                    label={`${column.field} of ${title}`}
                    readOnly={false}
                    withText
                    onUse={() => choose(column, true)}
                    onKeep={() => choose(column, false)}
                    onChosen={() => focusControl(document.getElementById(id))}
                  />
                ) : null}
              </dt>
              <dd id={id}>
                <EditableCell
                  column={column}
                  row={row}
                  rowLabel={title}
                  readOnly={false}
                  multiline
                  hideHeld
                  collectionID={collectionID}
                  onSave={(value, basedOn) =>
                    writes.saveCell(row, column.field, value, basedOn)
                  }
                  onAccept={() => choose(column, true)}
                  onKeep={() => choose(column, false)}
                />
              </dd>
            </div>
          );
        })}
      </dl>
      <div aria-live="polite" className="sr-only">
        {announcement}
      </div>
    </>
  );
}
