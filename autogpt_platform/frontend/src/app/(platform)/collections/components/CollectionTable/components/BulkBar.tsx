"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Select } from "@/components/atoms/Select/Select";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/molecules/Popover/Popover";
import { useState } from "react";
import { inputType, parseInput, type TableColumn } from "../helpers";
import { rowsText, type useRowSelection } from "../useRowSelection";

interface Props {
  columns: TableColumn[];
  selection: ReturnType<typeof useRowSelection>;
}

export function BulkBar({ columns, selection }: Props) {
  const [confirming, setConfirming] = useState(false);
  const count = selection.selected.length;
  return (
    <div
      role="region"
      aria-label="Selected rows"
      className="flex flex-wrap items-center gap-2 rounded-xl bg-surface-muted px-3 py-2"
    >
      <Text variant="body-sm" weight="medium">
        {rowsText(count)} selected
      </Text>
      <SetField columns={columns} selection={selection} />
      <Button
        size="xs"
        shape="sharp"
        variant="ghost"
        tone="quiet-danger"
        onClick={() => setConfirming(true)}
      >
        Delete
      </Button>
      <Button
        size="xs"
        shape="sharp"
        variant="ghost"
        className="ml-auto"
        onClick={selection.clear}
      >
        Clear selection
      </Button>
      <Dialog
        controlled={{ isOpen: confirming, set: setConfirming }}
        styling={{ maxWidth: "28rem" }}
        title={`Delete ${rowsText(count)}?`}
      >
        <Dialog.Content>
          <div className="flex flex-col gap-3">
            <Text variant="body">
              They go to Deleted rows with any rows that belong to them, and can
              be restored from there.
            </Text>
            <div className="flex justify-end gap-2">
              <Button variant="secondary" onClick={() => setConfirming(false)}>
                Cancel
              </Button>
              <Button
                variant="destructive"
                loading={selection.isBusy}
                onClick={async () => {
                  await selection.deleteSelected();
                  setConfirming(false);
                }}
              >
                Delete {rowsText(count)}
              </Button>
            </div>
          </div>
        </Dialog.Content>
      </Dialog>
    </div>
  );
}

function SetField({ columns, selection }: Props) {
  const settable = columns.filter(
    (c) => !c.formula && c.type !== "file" && c.type !== "link",
  );
  const [open, setOpen] = useState(false);
  const [field, setField] = useState(settable[0]?.field ?? "");
  const [value, setValue] = useState("");
  const column = settable.find((c) => c.field === field);
  if (!column) return null;
  // A picker starts on no choice, which must not reach every row as an untick or a clear.
  const picks = column.type === "checkbox" || Boolean(column.options?.length);

  async function apply() {
    if (!column) return;
    // A picked option is one value even with a comma in it; only typed text splits.
    const typed =
      column.type === "checkbox"
        ? value === "true"
        : picks && column.type === "multi_select"
          ? [value]
          : parseInput(column.type, value);
    if (await selection.setField(column.field, typed)) setOpen(false);
  }

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button size="xs" shape="sharp" variant="ghost">
          Set a field…
        </Button>
      </PopoverTrigger>
      <PopoverContent
        align="start"
        collisionPadding={12}
        aria-label="Set a field on the selected rows"
        className="w-72 max-w-[calc(100vw-1.5rem)]"
      >
        <div className="flex flex-col gap-2">
          <Select
            id="bulk-field"
            label="Field"
            size="small"
            labelVariant="small"
            wrapperClassName="!mb-0"
            value={field}
            onValueChange={(next) => {
              setField(next);
              setValue("");
            }}
            options={settable.map((c) => ({ value: c.field, label: c.field }))}
          />
          {picks ? (
            <Select
              id="bulk-value"
              label="Value"
              size="small"
              labelVariant="small"
              wrapperClassName="!mb-0"
              value={value}
              onValueChange={setValue}
              options={
                column.type === "checkbox"
                  ? [
                      { value: "true", label: "Ticked" },
                      { value: "false", label: "Not ticked" },
                    ]
                  : (column.options ?? []).map((o) => ({ value: o, label: o }))
              }
            />
          ) : (
            <Input
              id="bulk-value"
              label="Value"
              size="small"
              labelVariant="small"
              wrapperClassName="!mb-0"
              type={inputType(column.type)}
              value={value}
              onChange={(e) => setValue(e.target.value)}
            />
          )}
          <Button
            size="small"
            loading={selection.isBusy}
            disabled={picks && !value}
            onClick={apply}
          >
            Set on {rowsText(selection.selected.length)}
          </Button>
        </div>
      </PopoverContent>
    </Popover>
  );
}
