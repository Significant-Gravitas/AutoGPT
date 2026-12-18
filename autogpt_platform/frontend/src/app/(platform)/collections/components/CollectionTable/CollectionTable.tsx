"use client";

import type { Condition } from "@/app/api/__generated__/models/condition";
import type { Sort } from "@/app/api/__generated__/models/sort";
import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { useState } from "react";
import type { PageButton } from "@/app/api/__generated__/models/pageButton";
import { hopPaths } from "../RowButtons/helpers";
import { useRowButtons } from "../RowButtons/useRowButtons";
import { RowSheet } from "../RowSheet/RowSheet";
import { useRowSheet } from "../RowSheet/useRowSheet";
import { Checkbox } from "@/components/atoms/Checkbox/Checkbox";
import { BulkBar } from "./components/BulkBar";
import { DeleteOwnedDialog } from "./components/DeleteOwnedDialog";
import { HeldDot } from "./components/HeldValue/HeldValue";
import { TableRowView } from "./components/TableRowView";
import { ColumnHeader } from "./components/ColumnHeader";
import { NewRowForm } from "./components/NewRowForm";
import { type TableColumn, type TableRow, waitingText } from "./helpers";
import { useCollectionTable } from "./useCollectionTable";

interface Props {
  collectionID: string;
  columns: TableColumn[];
  rows: TableRow[];
  total: number;
  /** Where the rows after the given ones start. */
  nextCursor?: string | null;
  /** Held values across the rows, before this table's own narrowing. */
  waiting?: number;
  filter?: Condition[];
  sort?: Sort | null;
  /** Where a header click's sort goes when the page keeps it, as a saved view does. */
  onSort?(sort: Sort): void;
  readOnly: boolean;
  /** A tick per row, and actions on the ticked rows together. */
  selectable?: boolean;
  /** Left out of "Set a field…": one value on many rows can't stay unique. */
  keyField?: string | null;
  buttons?: PageButton[];
  /** Absent where nothing runs, as in a chat preview. */
  onRunStarted?(libraryAgentID: string, runID: string): void;
}

export function CollectionTable({
  collectionID,
  columns,
  rows,
  total,
  nextCursor = null,
  waiting = 0,
  filter = [],
  sort = null,
  onSort,
  readOnly,
  selectable = false,
  keyField = null,
  buttons = [],
  onRunStarted,
}: Props) {
  const table = useCollectionTable({
    collectionID,
    columns,
    rows,
    total,
    nextCursor,
    waiting,
    filter,
    sort,
    onSort,
    hops: hopPaths(buttons),
  });
  const [adding, setAdding] = useState(false);
  const runs = useRowButtons({
    onRunStarted,
    onRunFinished: () => void table.refresh(),
  });
  const sheet = useRowSheet();
  const runnable = onRunStarted ? buttons : [];
  const hasActions = !readOnly || runnable.length > 0;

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
      {selectable && table.selection.selected.length ? (
        <BulkBar
          columns={columns.filter((column) => column.field !== keyField)}
          selection={table.selection}
        />
      ) : null}
      {adding ? (
        <NewRowForm
          columns={columns.filter(
            (column) => !column.formula && column.type !== "file",
          )}
          onAdd={table.addRow}
          onCancel={() => setAdding(false)}
        />
      ) : null}
      {/* relative: the sr-only header is absolute, and would widen the page past a phone's screen. */}
      <div className="relative overflow-x-auto rounded-xl bg-surface smooth-shadow-ring-sm">
        <table className="w-full border-collapse text-left">
          <thead className="bg-gradient-to-b from-surface-muted to-surface-hover/50">
            <tr>
              {selectable ? (
                <th scope="col" className="w-10 pl-4">
                  <Checkbox
                    aria-label="Select all rows shown"
                    checked={allTicked(table.rows, table.selection)}
                    onCheckedChange={() =>
                      table.selection.toggleAll(table.rows.map((r) => r.id))
                    }
                  />
                </th>
              ) : null}
              {columns.map((column) => (
                <ColumnHeader
                  key={column.field}
                  column={column}
                  sort={table.sort}
                  onSort={table.sortBy}
                />
              ))}
              {hasActions ? (
                <th scope="col" className="w-10 px-2">
                  <span className="sr-only">Actions</span>
                </th>
              ) : null}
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
                buttons={runnable}
                runs={runs}
                selection={selectable ? table.selection : undefined}
                onOpen={
                  readOnly ? undefined : () => sheet.open(collectionID, row.id)
                }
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
        <div className="flex items-center gap-3">
          <Text variant="small" tone="secondary">
            {table.rows.length.toLocaleString("en-US")} of{" "}
            {table.total.toLocaleString("en-US")} rows
          </Text>
          {table.hasMore ? (
            <Button
              size="xs"
              shape="sharp"
              variant="outline"
              loading={table.isNarrowing}
              onClick={() => table.loadMore()}
            >
              Load more
            </Button>
          ) : null}
        </div>
      ) : null}
      {readOnly ? null : <DeleteOwnedDialog columns={columns} table={table} />}
      {readOnly ? null : (
        <RowSheet sheet={sheet} buttons={runnable} runs={runs} />
      )}
    </div>
  );
}

function allTicked(
  rows: { id: string }[],
  selection: { isSelected(id: string): boolean },
) {
  // The Checkbox atom draws "indeterminate" as a tick, which reads as all.
  return rows.length > 0 && rows.every((row) => selection.isSelected(row.id));
}
