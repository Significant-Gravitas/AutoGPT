import type { Command as CommandPrimitive } from "cmdk";
import { forwardRef, type ComponentPropsWithoutRef } from "react";

import { Checkbox } from "@/components/atoms/Checkbox/Checkbox";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

import { CommandItem } from "./Command";

interface Props extends ComponentPropsWithoutRef<typeof CommandPrimitive.Item> {
  isPicked: boolean;
}

/** A row of the `field` variant: what it stands for, and a tick box. A row
 *  that can't be picked keeps its text readable, since that says why. */
export const FieldItem = forwardRef<HTMLDivElement, Props>(function FieldItem(
  { isPicked, className, children, ...props },
  ref,
) {
  return (
    <CommandItem
      ref={ref}
      data-slot="multi-select-item"
      {...props}
      aria-checked={isPicked}
      className={cn(
        "group min-h-11 cursor-pointer gap-3 rounded-lg transition-colors data-[disabled=true]:opacity-100",
        className,
      )}
    >
      {typeof children === "string" ? (
        <span className="min-w-0 flex-1 group-aria-disabled:opacity-50">
          <Text as="span" variant="body" tone="inherit" className="break-words">
            {children}
          </Text>
        </span>
      ) : (
        children
      )}
      <Checkbox
        aria-hidden
        tabIndex={-1}
        checked={isPicked}
        disabled={props.disabled}
        className="pointer-events-none"
      />
    </CommandItem>
  );
});
