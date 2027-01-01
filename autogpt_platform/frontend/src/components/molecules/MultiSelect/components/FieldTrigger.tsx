import { ArrowDown01Icon, Cancel01Icon } from "@hugeicons/core-free-icons";
import {
  forwardRef,
  type HTMLAttributes,
  type KeyboardEvent,
  type MouseEvent,
  useState,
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
>(function FieldTrigger({ className, children, onMouseDown, ...props }, ref) {
  const { value, open, setOpen, activeIndex, describeValue } = useMultiSelect();
  const chosen = value.map((item) => ({ item, ...describeValue(item) }));
  const { ref: chipsRef, count } = useChipsThatFit(
    chosen.map(({ label }) => label),
  );
  // For as long as the list is open.
  const [isExpanded, setIsExpanded] = useState(false);
  if (isExpanded && !open) setIsExpanded(false);
  // Walking along the chips with the arrow keys brings all of them back too.
  const isAllShown = isExpanded || activeIndex !== -1;
  const shown = isAllShown ? chosen.length : count;

  // The whole box is the field: a press anywhere starts typing.
  function handleMouseDown(event: MouseEvent<HTMLDivElement>) {
    onMouseDown?.(event);
    const input = event.currentTarget.querySelector("input");
    if (!input || event.target === input) return;
    event.preventDefault();
    const isArrow =
      event.target instanceof Element &&
      event.target.closest('[data-slot="multi-select-arrow"]');
    if (isArrow && open) return setOpen(false);
    input.focus();
    setOpen(true);
  }

  function showAll() {
    const input = chipsRef.current?.querySelector("input");
    if (!input) return;
    setOpen(true);
    setIsExpanded(true);
    input.focus();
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
          <button
            type="button"
            data-count
            data-slot="multi-select-more"
            aria-label={`Show ${chosen.length - shown} more`}
            // On the press, not the click: the list it opens can move the field
            // before the finger lifts.
            onMouseDown={(event) => {
              event.preventDefault();
              event.stopPropagation();
              showAll();
            }}
            onKeyDown={keepKey}
            onClick={showAll}
            className="h-8 min-w-8 rounded-pill px-1 text-foreground-secondary outline-none hover:bg-surface-hover focus-visible:ring-2 focus-visible:ring-focus max-md:h-9 max-md:min-w-9"
          >
            <Text as="span" variant="small" weight="medium" tone="inherit">
              +{chosen.length - shown}
            </Text>
          </button>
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

// Enter on a button in the box must not reach the list, which would tick a row.
function keepKey(event: KeyboardEvent) {
  event.stopPropagation();
}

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
