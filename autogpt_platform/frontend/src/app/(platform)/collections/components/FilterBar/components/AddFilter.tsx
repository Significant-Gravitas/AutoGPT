"use client";

import type { Condition } from "@/app/api/__generated__/models/condition";
import type { ConditionOp } from "@/app/api/__generated__/models/conditionOp";
import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Select } from "@/components/atoms/Select/Select";
import { Text } from "@/components/atoms/Text/Text";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/molecules/Popover/Popover";
import { useState } from "react";
import { inputType, type TableColumn } from "../../CollectionTable/helpers";
import {
  needsValue,
  opsFor,
  opWords,
  WRITERS,
  WRITTEN_BY,
} from "../filterWords";

interface Props {
  columns: TableColumn[];
  onAdd(condition: Condition): void;
}

export function AddFilter({ columns, onAdd }: Props) {
  const [open, setOpen] = useState(false);
  const [field, setField] = useState(columns[0]?.field ?? WRITTEN_BY);
  const [pickedOp, setOp] = useState<ConditionOp>("is");
  const [value, setValue] = useState("");
  const column = columns.find((c) => c.field === field);
  const type = field === WRITTEN_BY ? "writer" : (column?.type ?? "text");
  const ops = opsFor(type);
  // A file field takes no "is", so it starts on the first condition it does take.
  const op = ops.includes(pickedOp) ? pickedOp : ops[0];
  const choices = valueChoices(type, column);
  const counted = op === "last_days" || op === "next_days";
  // The rows route refuses any other count, which would leave the table empty.
  const badDays = counted && Boolean(value.trim()) && !isDayCount(value);

  function pickField(next: string) {
    setField(next);
    setOp("is");
    setValue("");
  }

  function add() {
    onAdd({ field, op, value: needsValue(op) ? typed(type, op, value) : null });
    setOpen(false);
    setValue("");
  }

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button size="xs" shape="sharp" variant="outline">
          + Filter
        </Button>
      </PopoverTrigger>
      <PopoverContent
        align="start"
        collisionPadding={12}
        aria-label="Add a filter"
        className="w-72 max-w-[calc(100vw-1.5rem)]"
      >
        <div className="flex flex-col gap-2">
          <Select
            id="filter-field"
            label="Field"
            size="small"
            labelVariant="small"
            wrapperClassName="!mb-0"
            value={field}
            onValueChange={pickField}
            options={[
              ...columns.map((c) => ({ value: c.field, label: c.field })),
              { value: WRITTEN_BY, label: "Written by" },
            ]}
          />
          <Select
            id="filter-op"
            label="Condition"
            size="small"
            labelVariant="small"
            wrapperClassName="!mb-0"
            value={op}
            onValueChange={(next) => setOp(next as ConditionOp)}
            options={ops.map((o) => ({ value: o, label: opWords(o, type) }))}
          />
          {!needsValue(op) ? null : choices ? (
            <Select
              id="filter-value"
              label="Value"
              size="small"
              labelVariant="small"
              wrapperClassName="!mb-0"
              value={value}
              onValueChange={setValue}
              options={choices}
            />
          ) : (
            <Input
              id="filter-value"
              label={counted ? "Days" : "Value"}
              size="small"
              labelVariant="small"
              wrapperClassName="!mb-0"
              type={counted ? "number" : inputType(column?.type ?? "text")}
              value={value}
              onChange={(e) => setValue(e.target.value)}
            />
          )}
          {badDays ? (
            <Text variant="small" tone="error">
              1 to 366 days
            </Text>
          ) : null}
          <Button
            size="small"
            disabled={(needsValue(op) && !value.trim()) || badDays}
            onClick={add}
          >
            Add filter
          </Button>
        </div>
      </PopoverContent>
    </Popover>
  );
}

function valueChoices(type: string, column: TableColumn | undefined) {
  if (type === "writer") return WRITERS;
  if (type === "checkbox") {
    return [
      { value: "true", label: "Ticked" },
      { value: "false", label: "Not ticked" },
    ];
  }
  if (column?.options?.length) {
    return column.options.map((o) => ({ value: o, label: o }));
  }
  return null;
}

function isDayCount(text: string) {
  const days = Number(text.trim());
  return Number.isInteger(days) && days >= 1 && days <= 366;
}

function typed(type: string, op: ConditionOp, text: string) {
  const trimmed = text.trim();
  if (op === "last_days" || op === "next_days" || type === "number") {
    return Number(trimmed);
  }
  if (type === "checkbox") return trimmed === "true";
  return trimmed;
}
