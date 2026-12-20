import type { Sort } from "@/app/api/__generated__/models/sort";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { ArrowDown01Icon, ArrowUp01Icon } from "@hugeicons/core-free-icons";
import { isNumeric, isSortable, type TableColumn } from "../helpers";

interface Props {
  column: TableColumn;
  sort: Sort | null;
  onSort(field: string): void;
}

export function ColumnHeader({ column, sort, onSort }: Props) {
  const sorted = sort?.field === column.field ? sort.direction : null;
  const label = (
    <Text as="span" variant="small" weight="medium" tone="secondary">
      {column.field}
    </Text>
  );
  return (
    <th
      scope="col"
      aria-sort={
        sorted === "asc"
          ? "ascending"
          : sorted === "desc"
            ? "descending"
            : undefined
      }
      className={cn(
        "px-4 py-2.5 font-normal whitespace-nowrap",
        isNumeric(column) && "text-right",
      )}
    >
      {isSortable(column) ? (
        <button
          type="button"
          aria-label={`Sort by ${column.field}`}
          className={cn(
            "inline-flex items-center gap-1 rounded-md hover:bg-surface-hover",
            isNumeric(column) && "flex-row-reverse",
          )}
          onClick={() => onSort(column.field)}
        >
          {label}
          {sorted ? (
            <Icon
              icon={sorted === "desc" ? ArrowDown01Icon : ArrowUp01Icon}
              size={12}
              tone="muted"
            />
          ) : null}
        </button>
      ) : (
        label
      )}
    </th>
  );
}
