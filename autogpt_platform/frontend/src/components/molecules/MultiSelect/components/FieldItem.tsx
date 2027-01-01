import { Tick02Icon } from "@hugeicons/core-free-icons";
import type { Command as CommandPrimitive } from "cmdk";
import { forwardRef, type ComponentPropsWithoutRef } from "react";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

import { CommandItem } from "./Command";

interface Props extends ComponentPropsWithoutRef<typeof CommandPrimitive.Item> {
  isPicked: boolean;
  /** Dimmed like a row that can't be picked, though this one reacts. */
  isDimmed?: boolean;
}

/** A row of the `field` variant: what it stands for, and a tick box. A row
 *  that can't be picked is dimmed, but not the text that says why: content of
 *  its own dims its name with `group-aria-disabled:opacity-50`, as `TeamRow`
 *  does. `aria-checked` says what is ticked; `aria-selected` is cmdk's, for the
 *  row the keys are on. */
export const FieldItem = forwardRef<HTMLDivElement, Props>(function FieldItem(
  { isPicked, isDimmed = false, className, children, ...props },
  ref,
) {
  return (
    <CommandItem
      ref={ref}
      data-slot="multi-select-item"
      {...props}
      aria-checked={isPicked}
      data-dimmed={isDimmed || undefined}
      className={cn(
        "group min-h-11 cursor-pointer gap-3 rounded-lg transition-colors data-[disabled=true]:opacity-100",
        className,
      )}
    >
      {typeof children === "string" ? (
        <span className="min-w-0 flex-1 group-aria-disabled:opacity-50 group-data-dimmed:opacity-50">
          <Text as="span" variant="body" tone="inherit" className="break-words">
            {children}
          </Text>
        </span>
      ) : (
        children
      )}
      <TickBox isTicked={isPicked} />
    </CommandItem>
  );
});

// Looks like `Checkbox` and only shows the state: inside a form, a live one
// would add a field of its own to it.
function TickBox({ isTicked }: { isTicked: boolean }) {
  return (
    <span
      aria-hidden
      data-slot="multi-select-tick"
      data-state={isTicked ? "checked" : "unchecked"}
      className="flex size-4 shrink-0 items-center justify-center rounded-sm border border-action-hover shadow group-aria-disabled:opacity-50 group-data-dimmed:opacity-50 data-[state=checked]:border-action data-[state=checked]:bg-action data-[state=checked]:text-action-foreground"
    >
      {isTicked ? <Icon icon={Tick02Icon} size={16} /> : null}
    </span>
  );
}
