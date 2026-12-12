"use client";

import type { Condition } from "@/app/api/__generated__/models/condition";
import type { Sort } from "@/app/api/__generated__/models/sort";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { Delete02Icon } from "@hugeicons/core-free-icons";
import { useState } from "react";
import { EditableCell } from "./components/EditableCell";
import { HeldDot } from "./components/HeldValue/HeldValue";
import { NewRowForm } from "./components/NewRowForm";
import {
  isNumeric,
  rowLabel,
  type TableColumn,
  type TableRow,
  waitingText,
} from "./helpers";
import { useCollectionTable } from "./useCollectionTable";

interface Props {
  collectionID: string;
  columns: TableColumn[];
  rows: TableRow[];
  total: number;
  /** Held values across the rows, before this table's own narrowing. */
  waiting?: number;
  filter?: Condition[];
  sort?: Sort | null;
  readOnly: boolean;
}

export function CollectionTable({
  collectionID,
  columns,
  rows,
  total,
  waiting = 0,
  filter = [],
  sort = null,
  readOnly,
}: Props) {
  const table = useCollectionTable({
    collectionID,
    columns,
    rows,
    total,
    waiting,
    filter,
    sort,
  });
  const [adding, setAdding] = useState(false);

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-2">
        <Input
          id={`search-${collectionID}`}
          label="Search rows"
          hideLabel
          size="small"
          placeholder="Search"
          wrapperClassName="!mb-0 w-48"
          value={table.search}
          onChange={(e) => table.setSearch(e.target.value)}
        />
        {table.chipField?.options?.map((option) => {
          const on = table.chips.includes(option);
          return (
            <Button
              key={option}
              size="xs"
              shape="sharp"
              variant={on ? "secondary" : "ghost"}
              aria-pressed={on}
              onClick={() => table.toggleChip(option)}
            >
              {option}
            </Button>
          );
        })}
        {table.waiting > 0 || table.waitingOnly ? (
          <Button
            size="xs"
            shape="sharp"
            variant={table.waitingOnly ? "secondary" : "ghost"}
            aria-pressed={table.waitingOnly}
            onClick={table.toggleWaiting}
          >
            <HeldDot />
            {waitingText(table.waiting)}
          </Button>
        ) : null}
        {readOnly || adding ? null : (
          <Button
            size="small"
            variant="outline"
            className="ml-auto"
            onClick={() => setAdding(true)}
          >
            Add row
          </Button>
        )}
      </div>
      {adding ? (
        <NewRowForm
          columns={columns}
          onAdd={table.addRow}
          onCancel={() => setAdding(false)}
        />
      ) : null}
      {/* relative: the sr-only header is absolute, and would widen the page past a phone's screen. */}
      <div className="relative overflow-x-auto rounded-xl bg-surface smooth-shadow-ring-sm">
        <table className="w-full border-collapse text-left">
          <thead className="bg-gradient-to-b from-surface-muted to-surface-hover/50">
            <tr>
              {columns.map((column) => (
                <th
                  key={column.field}
                  scope="col"
                  className={cn(
                    "px-4 py-2.5 font-normal whitespace-nowrap",
                    isNumeric(column) && "text-right",
                  )}
                >
                  <Text
                    as="span"
                    variant="small"
                    weight="medium"
                    tone="secondary"
                  >
                    {column.field}
                  </Text>
                </th>
              ))}
              {readOnly ? null : (
                <th scope="col" className="w-10 px-2">
                  <span className="sr-only">Actions</span>
                </th>
              )}
            </tr>
          </thead>
          <tbody>
            {table.rows.map((row) => (
              <TableRowView
                key={row.id}
                collectionID={collectionID}
                row={row}
                columns={columns}
                readOnly={readOnly}
                table={table}
              />
            ))}
          </tbody>
        </table>
        {table.rows.length ? null : (
          <div className="flex flex-wrap items-center gap-3 px-4 py-6">
            <Text variant="body" tone="secondary">
              {table.isNarrowing
                ? "Looking…"
                : table.narrowFailed
                  ? "Couldn't load the matching rows."
                  : table.waitingOnly
                    ? "No updates waiting."
                    : "No rows."}
            </Text>
            {table.narrowFailed && !table.isNarrowing ? (
              <Button size="xs" variant="outline" onClick={table.retryNarrow}>
                Try again
              </Button>
            ) : null}
            {table.waitingOnly && !table.isNarrowing && !table.narrowFailed ? (
              <Button size="xs" variant="outline" onClick={table.toggleWaiting}>
                Show all rows
              </Button>
            ) : null}
          </div>
        )}
      </div>
      <div aria-live="polite" className="sr-only">
        {table.announcement}
      </div>
      {table.total > table.rows.length ? (
        <Text variant="small" tone="secondary">
          {table.rows.length} of {table.total.toLocaleString("en-US")} rows
        </Text>
      ) : null}
    </div>
  );
}

function TableRowView({
  collectionID,
  row,
  columns,
  readOnly,
  table,
}: {
  collectionID: string;
  row: TableRow;
  columns: TableColumn[];
  readOnly: boolean;
  table: ReturnType<typeof useCollectionTable>;
}) {
  const label = rowLabel(columns, row);
  return (
    <tr className="border-t border-separator">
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
            rowLabel={label}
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
      {readOnly ? null : (
        <td className="px-2 py-1.5 text-right align-middle">
          <Button
            size="icon-xs"
            shape="sharp"
            variant="ghost"
            aria-label={`Delete ${label}`}
            onClick={() => table.deleteRow(row)}
          >
            <Icon icon={Delete02Icon} size={16} />
          </Button>
        </td>
      )}
    </tr>
  );
}
