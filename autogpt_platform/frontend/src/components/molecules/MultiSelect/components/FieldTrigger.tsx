import { ArrowDown01Icon, Cancel01Icon } from "@hugeicons/core-free-icons";
import {
  forwardRef,
  type HTMLAttributes,
  type KeyboardEvent,
  type MouseEvent,
} from "react";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

import { useMultiSelect } from "./multi-select-context";
import { useChipsThatFit } from "./useChipsThatFit";

/** The box of the `field` variant: the chips, the place to type and an arrow. */
export const FieldTrigger = forwardRef<
  HTMLDivElement,
  HTMLAttributes<HTMLDivElement>
>(function FieldTrigger({ className, children, ...props }, ref) {
  const { value, open, setOpen, activeIndex, describeValue } = useMultiSelect();
  const chosen = value.map((item) => ({ item, ...describeValue(item) }));
  const { ref: chipsRef, count } = useChipsThatFit(
    chosen.map(({ label }) => label),
  );
  // Walking along the chips with the arrow keys brings all of them back.
  const shown = activeIndex === -1 ? count : chosen.length;

  // The whole box is the field: a press anywhere starts typing.
  function handleMouseDown(event: MouseEvent<HTMLDivElement>) {
    if (event.target instanceof HTMLInputElement) return;
    event.preventDefault();
    const isArrow =
      event.target instanceof Element &&
      event.target.closest('[data-slot="multi-select-arrow"]');
    if (isArrow && open) return setOpen(false);
    event.currentTarget.querySelector("input")?.focus();
    setOpen(true);
  }

  return (
    <div
      ref={ref}
      data-slot="multi-select-trigger"
      onMouseDown={handleMouseDown}
      className={cn(
        "flex cursor-text items-start gap-1 rounded-xl border border-border-base bg-surface py-1.5 pr-3 pl-2 text-body focus-within:border-brand focus-within:ring-1 focus-within:ring-brand",
        className,
      )}
      {...props}
    >
      <div
        ref={chipsRef}
        className="flex min-w-0 flex-1 flex-wrap items-center gap-1.5"
      >
        {chosen.slice(0, shown).map(({ item, label, content }, index) => (
          <Chip
            key={item}
            item={item}
            label={label}
            isActive={index === activeIndex}
          >
            {content ?? label}
          </Chip>
        ))}
        {shown < chosen.length && (
          <Text as="span" variant="small" weight="medium" tone="secondary">
            +{chosen.length - shown}
          </Text>
        )}
        {children}
      </div>
      <span
        aria-hidden
        data-slot="multi-select-arrow"
        className="flex h-8 shrink-0 cursor-pointer items-center max-md:h-9"
      >
        <Icon
          icon={ArrowDown01Icon}
          size={16}
          tone="muted"
          motion="transform"
          className={cn(open && "rotate-180")}
        />
      </span>
    </div>
  );
});

interface ChipProps {
  item: string;
  label: string;
  isActive: boolean;
  children: React.ReactNode;
}

function Chip({ item, label, isActive, children }: ChipProps) {
  const { onValueChange } = useMultiSelect();

  function handleRemove(event: MouseEvent<HTMLButtonElement>) {
    // The button goes with its chip, and would take the keyboard's place on
    // the page with it.
    if (document.activeElement === event.currentTarget) {
      event.currentTarget
        .closest('[data-slot="multi-select-trigger"]')
        ?.querySelector("input")
        ?.focus();
    }
    onValueChange(item);
  }

  // Enter on this button must not reach the list, which would tick a row.
  function keepKey(event: KeyboardEvent) {
    event.stopPropagation();
  }

  return (
    <span
      data-chip
      data-slot="multi-select-chip"
      className={cn(
        "inline-flex h-8 max-w-full min-w-0 cursor-default items-center rounded-pill bg-surface-hover pl-2 max-md:h-9",
        isActive && "ring-2 ring-foreground-tertiary",
      )}
    >
      <Text
        as="span"
        variant="small"
        weight="medium"
        tone="primary"
        className="flex min-w-0 items-center gap-1.5 truncate"
      >
        {children}
      </Text>
      <button
        type="button"
        data-slot="multi-select-remove"
        aria-label={`Remove ${label}`}
        onMouseDown={(event) => {
          event.preventDefault();
          event.stopPropagation();
        }}
        onKeyDown={keepKey}
        onClick={handleRemove}
        className="flex size-8 shrink-0 items-center justify-center rounded-pill text-foreground-secondary outline-none hover:text-foreground-base focus-visible:ring-2 focus-visible:ring-focus max-md:size-9"
      >
        <Icon aria-hidden icon={Cancel01Icon} size={14} />
      </button>
    </span>
  );
}
