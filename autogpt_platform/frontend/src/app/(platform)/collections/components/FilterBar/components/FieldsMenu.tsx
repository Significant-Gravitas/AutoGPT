"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Checkbox } from "@/components/atoms/Checkbox/Checkbox";
import { Text } from "@/components/atoms/Text/Text";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/molecules/Popover/Popover";
import type { TableColumn } from "../../CollectionTable/helpers";

interface Props {
  columns: TableColumn[];
  hidden: string[];
  onChange(hidden: string[]): void;
}

/** Which fields this view shows; a field added later shows until hidden. */
export function FieldsMenu({ columns, hidden, onChange }: Props) {
  // A name the collection no longer has, as after a rename, hides nothing.
  const kept = hidden.filter((h) => columns.some((c) => c.field === h));
  const shown = columns.length - kept.length;
  function toggle(field: string, on: boolean) {
    onChange(on ? kept.filter((h) => h !== field) : [...kept, field]);
  }
  return (
    <Popover>
      <PopoverTrigger asChild>
        <Button size="xs" shape="sharp" variant="ghost">
          {kept.length ? `Fields: ${shown} of ${columns.length}` : "Fields"}
        </Button>
      </PopoverTrigger>
      <PopoverContent
        align="start"
        collisionPadding={12}
        aria-label="Fields shown"
        className="w-60"
      >
        <div className="flex flex-col gap-2">
          <Text variant="small" tone="secondary">
            Show these fields
          </Text>
          {columns.map((column) => {
            const on = !hidden.includes(column.field);
            const id = `show-${column.field}`;
            return (
              <label
                key={column.field}
                htmlFor={id}
                className="flex items-center gap-2"
              >
                <Checkbox
                  id={id}
                  checked={on}
                  disabled={on && shown === 1}
                  onCheckedChange={(checked) =>
                    toggle(column.field, checked === true)
                  }
                />
                <Text variant="body-sm" as="span">
                  {column.field}
                </Text>
              </label>
            );
          })}
        </div>
      </PopoverContent>
    </Popover>
  );
}
