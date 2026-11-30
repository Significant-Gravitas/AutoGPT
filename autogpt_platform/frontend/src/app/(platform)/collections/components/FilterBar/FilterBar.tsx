"use client";

import type { ViewSpec } from "@/app/api/__generated__/models/viewSpec";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { isKey } from "@/lib/keyboard";
import { Cancel01Icon } from "@hugeicons/core-free-icons";
import type { TableColumn } from "../CollectionTable/helpers";
import { AddFilter } from "./components/AddFilter";
import { FieldsMenu } from "./components/FieldsMenu";
import { chipText } from "./filterWords";
import { MAX_FILTERS, useFilterBar } from "./useFilterBar";

interface Props {
  collectionID: string;
  columns: TableColumn[];
  spec: ViewSpec;
  onChange(change: Partial<ViewSpec>): void;
}

export function FilterBar({ collectionID, columns, spec, onChange }: Props) {
  const bar = useFilterBar({ collectionID, spec, onChange });
  const conditions = spec.conditions ?? [];
  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center gap-2">
        {conditions.map((condition, index) => {
          const text = chipText(condition, columns);
          return (
            <Button
              key={`${text}-${index}`}
              size="xs"
              shape="sharp"
              variant="secondary"
              aria-label={`Remove filter: ${text}`}
              onClick={() => bar.remove(index)}
            >
              {text}
              <Icon icon={Cancel01Icon} size={12} />
            </Button>
          );
        })}
        {conditions.length < MAX_FILTERS ? (
          <AddFilter columns={columns} onAdd={bar.add} />
        ) : (
          <Text variant="small" tone="secondary">
            Up to {MAX_FILTERS} filters
          </Text>
        )}
        <FieldsMenu
          columns={columns}
          hidden={spec.hidden ?? []}
          onChange={(hidden) => onChange({ hidden })}
        />
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <Input
          id={`fill-${collectionID}`}
          label="Describe the rows you want"
          hideLabel
          size="small"
          placeholder="Describe the rows you want, and Otto fills the filters"
          wrapperClassName="!mb-0 w-full max-w-md"
          value={bar.text}
          maxLength={300}
          onChange={(e) => bar.setText(e.target.value)}
          onKeyDown={(e) => {
            if (isKey(e, "Enter")) bar.fill();
          }}
        />
        <Button
          size="small"
          variant="outline"
          disabled={!bar.text.trim()}
          loading={bar.isFilling}
          onClick={bar.fill}
        >
          Fill
        </Button>
      </div>
      {bar.leftOut.length ? (
        <Text variant="small" tone="secondary">
          Otto left out what the filters can&rsquo;t say:{" "}
          {bar.leftOut.join("; ")}
        </Text>
      ) : null}
    </div>
  );
}
