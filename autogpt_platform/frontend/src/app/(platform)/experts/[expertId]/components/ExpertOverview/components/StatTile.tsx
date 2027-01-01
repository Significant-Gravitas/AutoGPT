import type { IconSvgElement } from "@hugeicons/react";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

interface Props {
  label: string;
  icon: IconSvgElement;
  value: number | string | null;
  detail?: string;
  /** The detail is something to see to. */
  isWarning?: boolean;
  isLoading?: boolean;
  /** Makes the whole tile a button, to where the figure comes from. */
  onOpen?: () => void;
}

const TILE_CLASS =
  "flex flex-col gap-1 rounded-2xl bg-surface p-4 smooth-shadow-ring-sm";

/** A headline number: the figure carries the tile, so no chart. */
export function StatTile({
  label,
  icon,
  value,
  detail,
  isWarning,
  isLoading,
  onOpen,
}: Props) {
  const content = (
    <>
      <div className="flex items-center gap-1.5 text-foreground-tertiary">
        <Icon icon={icon} size={14} aria-hidden />
        <Text variant="small" weight="medium" tone="muted">
          {label}
        </Text>
      </div>
      {isLoading ? (
        <Skeleton className="mt-1 h-8 w-16 rounded-md" />
      ) : (
        <p className="font-sans text-heading leading-9 font-semibold tracking-title text-foreground-strong tabular-nums">
          {value ?? "—"}
        </p>
      )}
      {detail ? (
        <Text variant="small" tone={isWarning ? "warning" : "muted"}>
          {detail}
        </Text>
      ) : null}
    </>
  );
  if (!onOpen) return <div className={TILE_CLASS}>{content}</div>;
  return (
    <button
      type="button"
      onClick={onOpen}
      className={cn(
        TILE_CLASS,
        "text-left transition-shadow outline-none hover:shadow-lift focus-visible:ring-2 focus-visible:ring-focus",
      )}
    >
      {content}
    </button>
  );
}
