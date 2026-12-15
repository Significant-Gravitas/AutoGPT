import type { LinkRef } from "@/app/api/__generated__/models/linkRef";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Link } from "@/components/atoms/Link/Link";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/molecules/Popover/Popover";
import { SearchInput } from "@/components/molecules/SearchInput/SearchInput";
import { Cancel01Icon } from "@hugeicons/core-free-icons";
import type { TableColumn, TableRow } from "../../helpers";
import { useLinkCell } from "./useLinkCell";

interface Props {
  column: TableColumn;
  row: TableRow;
  label: string;
  readOnly: boolean;
  onSave(value: unknown): Promise<boolean>;
}

export function LinkCell({ column, row, label, readOnly, onSave }: Props) {
  const cell = useLinkCell({ column, row, onSave });
  const canAdd = column.many || cell.linked.length === 0;
  return (
    <div className="flex flex-wrap items-center gap-1">
      {cell.linked.map((ref) => (
        <LinkChip
          key={ref.id}
          linked={ref}
          target={column.target}
          disabled={cell.isWriting}
          onRemove={readOnly ? undefined : () => cell.remove(ref.id)}
        />
      ))}
      {readOnly ? (
        cell.linked.length ? null : (
          <Text as="span" variant="body" tone="secondary">
            –
          </Text>
        )
      ) : (
        <Popover open={cell.open} onOpenChange={cell.setOpen}>
          <PopoverTrigger asChild>
            <Button
              size="xs"
              variant="ghost"
              shape="sharp"
              aria-label={`Choose ${label}`}
              data-cell-control
            >
              {canAdd ? "Choose" : "Change"}
            </Button>
          </PopoverTrigger>
          <PopoverContent align="start" className="w-64">
            <div className="flex flex-col gap-2">
              <SearchInput
                size="xsmall"
                value={cell.search}
                onChange={cell.setSearch}
                placeholder="Search"
                loading={cell.isSearching}
              />
              {cell.isError ? (
                <ErrorCard context="the rows to link" onRetry={cell.retry} />
              ) : cell.options.length ? (
                <ul className="flex flex-col">
                  {cell.options.map((option) => (
                    <li key={option.id}>
                      <Button
                        size="xs"
                        variant="ghost"
                        shape="sharp"
                        className="w-full justify-start"
                        disabled={cell.isWriting}
                        onClick={() => cell.choose(option.id)}
                      >
                        {option.title}
                      </Button>
                    </li>
                  ))}
                </ul>
              ) : (
                <Text variant="small" tone="secondary">
                  No rows match
                </Text>
              )}
            </div>
          </PopoverContent>
        </Popover>
      )}
    </div>
  );
}

export function LinkChip({
  linked,
  target,
  disabled,
  onRemove,
}: {
  linked: LinkRef;
  target: string | null | undefined;
  disabled?: boolean;
  onRemove?: () => void;
}) {
  return (
    <span className="inline-flex items-center gap-0.5 rounded-pill bg-surface-muted py-0.5 pr-1 pl-2">
      {target ? (
        <Link href={`/collections/${target}`}>{linked.title}</Link>
      ) : (
        <Text as="span" variant="small">
          {linked.title}
        </Text>
      )}
      {onRemove ? (
        <Button
          size="icon-2xs"
          variant="ghost"
          aria-label={`Remove ${linked.title}`}
          withTooltip={false}
          disabled={disabled}
          onClick={onRemove}
        >
          <Icon icon={Cancel01Icon} size={12} />
        </Button>
      ) : null}
    </span>
  );
}
