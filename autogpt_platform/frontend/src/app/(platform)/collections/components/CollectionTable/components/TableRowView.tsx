import type { PageButton } from "@/app/api/__generated__/models/pageButton";
import { Button } from "@/components/atoms/Button/Button";
import { Checkbox } from "@/components/atoms/Checkbox/Checkbox";
import { Icon } from "@/components/atoms/Icon/Icon";
import { cn } from "@/lib/utils";
import { ArrowExpand01Icon, Delete02Icon } from "@hugeicons/core-free-icons";
import { RowButtons } from "../../RowButtons/RowButtons";
import type { useRowButtons } from "../../RowButtons/useRowButtons";
import {
  isNumeric,
  rowLabel as labelOf,
  type TableColumn,
  type TableRow,
} from "../helpers";
import type { useCollectionTable } from "../useCollectionTable";
import type { useRowSelection } from "../useRowSelection";
import { EditableCell } from "./EditableCell";
import { HeldDot } from "./HeldValue/HeldValue";
import { hiddenHeld } from "./HeldValue/helpers";

export function TableRowView({
  collectionID,
  row,
  columns,
  readOnly,
  table,
  buttons,
  runs,
  selection,
  onOpen,
}: {
  collectionID: string;
  row: TableRow;
  columns: TableColumn[];
  readOnly: boolean;
  table: ReturnType<typeof useCollectionTable>;
  buttons: PageButton[];
  runs: ReturnType<typeof useRowButtons>;
  selection?: ReturnType<typeof useRowSelection>;
  onOpen?(): void;
}) {
  const rowLabel = labelOf(columns, row);
  return (
    <tr className="border-t border-separator">
      {selection ? (
        <td className="w-10 pl-4 align-middle">
          <Checkbox
            aria-label={`Select ${rowLabel}`}
            checked={selection.isSelected(row.id)}
            onCheckedChange={() => selection.toggle(row.id)}
          />
        </td>
      ) : null}
      {columns.map((column) => (
        <td
          key={column.field}
          className={cn(
            "px-4 py-2 align-middle",
            isNumeric(column) ? "text-right" : "min-w-32",
          )}
        >
          <EditableCell
            column={column}
            row={row}
            rowLabel={rowLabel}
            readOnly={readOnly}
            collectionID={collectionID}
            onSave={(value, basedOn) =>
              table.saveCell(row, column.field, value, basedOn)
            }
            onAccept={() => table.acceptPending(row, column)}
            onKeep={() => table.keepMine(row, column)}
          />
        </td>
      ))}
      {readOnly && !buttons.length ? null : (
        <td className="px-2 py-1.5 align-middle">
          <div className="flex items-center justify-end gap-1.5">
            <RowButtons
              buttons={buttons}
              row={row}
              rowLabel={rowLabel}
              actions={runs}
            />
            {onOpen ? (
              <Button
                size="icon-xs"
                shape="sharp"
                variant="ghost"
                aria-label={openLabel(rowLabel, hiddenHeld(row, columns))}
                onClick={onOpen}
              >
                <span className="relative flex">
                  <Icon icon={ArrowExpand01Icon} size={16} />
                  {hiddenHeld(row, columns) ? (
                    <span className="absolute -top-1 -right-1 flex">
                      <HeldDot />
                    </span>
                  ) : null}
                </span>
              </Button>
            ) : null}
            {readOnly ? null : (
              <Button
                size="icon-xs"
                shape="sharp"
                variant="ghost"
                aria-label={`Delete ${rowLabel}`}
                onClick={() => table.deleteRow(row)}
              >
                <Icon icon={Delete02Icon} size={16} />
              </Button>
            )}
          </div>
        </td>
      )}
    </tr>
  );
}

/** "Open INV-2003, 1 update waiting" when a hidden field holds one. */
function openLabel(rowLabel: string, waiting: number) {
  if (!waiting) return `Open ${rowLabel}`;
  return `Open ${rowLabel}, ${waiting} ${waiting === 1 ? "update" : "updates"} waiting`;
}
