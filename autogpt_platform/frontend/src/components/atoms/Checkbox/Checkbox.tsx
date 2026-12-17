"use client";

import * as CheckboxPrimitive from "@radix-ui/react-checkbox";
import { Tick02Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import * as React from "react";

import { cn } from "@/lib/utils";

// `accent`: a filter list's violet check on a light grey box.
const TONES = {
  accent:
    "border border-border-strong shadow-none data-[state=checked]:border-none data-[state=checked]:bg-accent-strong data-[state=checked]:text-foreground-on-color",
} as const;

// `large`: a list a person ticks through with a finger, such as the parts of
// a grouped approval. Its focus ring stands off the box, so it shows on a
// ticked box's dark fill too.
const SIZES = {
  default: "h-4 w-4",
  large:
    "size-4.5 focus-visible:ring-2 focus-visible:ring-offset-2 focus-visible:ring-offset-surface",
} as const;

interface Props
  extends React.ComponentPropsWithoutRef<typeof CheckboxPrimitive.Root> {
  tone?: keyof typeof TONES;
  size?: keyof typeof SIZES;
}

const Checkbox = React.forwardRef<
  React.ElementRef<typeof CheckboxPrimitive.Root>,
  Props
>(({ className, tone, size = "default", ...props }, ref) => (
  <CheckboxPrimitive.Root
    ref={ref}
    data-slot="checkbox"
    className={cn(
      "peer shrink-0 rounded-sm border border-action-hover shadow focus-visible:ring-1 focus-visible:ring-focus focus-visible:outline-none disabled:cursor-not-allowed disabled:opacity-50 data-[state=checked]:border-action data-[state=checked]:bg-action data-[state=checked]:text-action-foreground",
      SIZES[size],
      tone && TONES[tone],
      className,
    )}
    {...props}
  >
    <CheckboxPrimitive.Indicator
      data-slot="checkbox-indicator"
      className="flex items-center justify-center text-current"
    >
      <Icon
        aria-hidden
        icon={Tick02Icon}
        data-slot="checkbox-icon"
        className={size === "large" ? "size-4.5" : "h-4 w-4"}
      />
    </CheckboxPrimitive.Indicator>
  </CheckboxPrimitive.Root>
));
Checkbox.displayName = CheckboxPrimitive.Root.displayName;

export { Checkbox };
