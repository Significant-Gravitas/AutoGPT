"use client";

import type { ViewSpec } from "@/app/api/__generated__/models/viewSpec";
import type { ViewSpecKind } from "@/app/api/__generated__/models/viewSpecKind";
import type { ViewSpecValue } from "@/app/api/__generated__/models/viewSpecValue";
import { Button } from "@/components/atoms/Button/Button";
import { Select } from "@/components/atoms/Select/Select";
import type { TableColumn } from "../CollectionTable/helpers";

interface Props {
  columns: TableColumn[];
  spec: ViewSpec;
  onChange(change: Partial<ViewSpec>): void;
}

const KINDS: { kind: ViewSpecKind; label: string }[] = [
  { kind: "table", label: "Table" },
  { kind: "board", label: "Board" },
  { kind: "cards", label: "Cards" },
  { kind: "chart", label: "Chart" },
];

/** How the view lays its rows out, and what a board or chart groups them by. */
export function ViewKind({ columns, spec, onChange }: Props) {
  const kind = spec.kind ?? "table";
  const selects = columns.filter((c) => c.type === "select");
  const groupable = columns.filter(
    (c) => c.type === "select" || c.type === "date",
  );
  const numbers = columns.filter((c) => c.type === "number");

  function pick(next: ViewSpecKind) {
    const pool = next === "board" ? selects : groupable;
    const keeps = pool.some((c) => c.field === spec.group_by);
    onChange({
      kind: next,
      group_by:
        next === "board" || next === "chart"
          ? keeps
            ? spec.group_by
            : (pool[0]?.field ?? null)
          : spec.group_by,
    });
  }

  return (
    <div className="flex flex-wrap items-end gap-2">
      <div className="flex gap-1" role="group" aria-label="Show as">
        {KINDS.map((option) => {
          const unavailable =
            (option.kind === "board" && !selects.length) ||
            (option.kind === "chart" && !groupable.length);
          return (
            <Button
              key={option.kind}
              size="xs"
              shape="sharp"
              variant={kind === option.kind ? "secondary" : "ghost"}
              aria-pressed={kind === option.kind}
              disabled={unavailable}
              title={
                unavailable
                  ? `A ${option.label.toLowerCase()} needs a select field`
                  : undefined
              }
              onClick={() => pick(option.kind)}
            >
              {option.label}
            </Button>
          );
        })}
      </div>
      {kind === "board" || kind === "chart" ? (
        <Select
          id="view-group"
          label="Group by"
          size="small"
          value={spec.group_by ?? ""}
          onValueChange={(group_by) => onChange({ group_by })}
          options={(kind === "board" ? selects : groupable).map((c) => ({
            value: c.field,
            label: c.field,
          }))}
        />
      ) : null}
      {kind === "chart" ? (
        <Select
          id="view-value"
          label="Value"
          size="small"
          value={chartValue(spec)}
          onValueChange={(choice) => {
            const [value, value_field] = choice.split(":");
            onChange({
              value: value as ViewSpecValue,
              value_field: value_field ?? null,
            });
          }}
          options={[
            { value: "count", label: "Number of rows" },
            ...numbers.map((c) => ({
              value: `sum:${c.field}`,
              label: `Total ${c.field}`,
            })),
          ]}
        />
      ) : null}
    </div>
  );
}

function chartValue(spec: ViewSpec) {
  return spec.value && spec.value !== "count" && spec.value_field
    ? `${spec.value}:${spec.value_field}`
    : "count";
}
