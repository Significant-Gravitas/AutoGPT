import { Tick02Icon } from "@hugeicons/core-free-icons";
import type { ComponentPropsWithoutRef } from "react";

import { Icon } from "@/components/atoms/Icon/Icon";
import { cn } from "@/lib/utils";

interface Props
  extends Omit<
    ComponentPropsWithoutRef<"button">,
    "type" | "role" | "disabled" | "onSelect"
  > {
  isSelected: boolean;
  /** Can be read and reached, not picked. Its row says why. */
  isDisabled?: boolean;
  /** In a drawer: taller, with an empty circle on the rows not picked. */
  isDrawer: boolean;
  onSelect: () => void;
}

/** One choice in a `radiogroup` of teams, around a `TeamRow` or `NamedRow`. */
export function TeamChoice({
  isSelected,
  isDisabled = false,
  isDrawer,
  onSelect,
  className,
  children,
  ...props
}: Props) {
  return (
    <button
      {...props}
      type="button"
      role="radio"
      aria-checked={isSelected}
      aria-disabled={isDisabled || undefined}
      onClick={() => {
        if (!isDisabled) onSelect();
      }}
      className={cn(
        "group flex w-full items-center gap-3 rounded-lg px-2 text-left transition-colors outline-none focus-visible:ring-1 focus-visible:ring-focus focus-visible:ring-inset",
        isDrawer ? "min-h-12 py-2" : "min-h-10 py-1.5",
        isDisabled
          ? "cursor-default"
          : "hover:bg-surface-hover focus-visible:bg-surface-hover",
        isSelected && "bg-surface-hover",
        className,
      )}
    >
      {children}
      {(!isDisabled || isSelected) && (
        <PickedMark isSelected={isSelected} isDrawer={isDrawer} />
      )}
    </button>
  );
}

function PickedMark({
  isSelected,
  isDrawer,
}: Pick<Props, "isSelected" | "isDrawer">) {
  if (!isDrawer) {
    return isSelected ? (
      <Icon icon={Tick02Icon} size={16} className="shrink-0" />
    ) : null;
  }
  return <RoundMark isSelected={isSelected} />;
}

/** A circle, filled with a tick when picked. */
export function RoundMark({ isSelected }: Pick<Props, "isSelected">) {
  return (
    <span
      aria-hidden
      className={cn(
        "flex size-5 shrink-0 items-center justify-center rounded-full border",
        isSelected
          ? "border-action bg-action text-action-foreground"
          : "border-border-strong",
      )}
    >
      {isSelected && <Icon icon={Tick02Icon} size={12} />}
    </span>
  );
}
