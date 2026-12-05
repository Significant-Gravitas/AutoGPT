import { Tick02Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

interface Props {
  number?: number;
  label: string;
  name?: string;
  isCurrent?: boolean;
  isDone?: boolean;
  onClick?: () => void;
}

/** One step of the card stepper: a number and a short label. */
export function StepChip({
  number,
  label,
  name,
  isCurrent = false,
  isDone = false,
  onClick,
}: Props) {
  return (
    <button
      type="button"
      disabled={isDone}
      onClick={onClick}
      aria-label={name}
      aria-current={isCurrent ? "step" : undefined}
      className={cn(
        "inline-flex h-9 max-w-44 shrink-0 items-center gap-2 rounded-pill border bg-surface pr-3.5 pl-1.5 transition-colors duration-fast focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none motion-reduce:transition-none",
        isCurrent
          ? "border-action"
          : "border-border-base hover:border-border-strong",
        isDone && "cursor-default hover:border-border-base",
      )}
    >
      <span
        aria-hidden
        className={cn(
          "grid size-6 shrink-0 place-items-center rounded-full",
          isCurrent && "bg-action text-action-foreground",
          isDone && "bg-success-surface",
          !isCurrent && !isDone && "bg-surface-hover",
        )}
      >
        {isDone ? (
          <Icon icon={Tick02Icon} size={13} tone="success" />
        ) : (
          <Text
            as="span"
            variant="small"
            weight="semibold"
            tabular
            tone={isCurrent ? "inherit" : "secondary"}
          >
            {number}
          </Text>
        )}
      </span>
      <Text
        as="span"
        variant="body"
        weight="medium"
        tone={isDone ? "subtle" : isCurrent ? "primary" : "secondary"}
        className="truncate"
      >
        {label}
      </Text>
    </button>
  );
}
