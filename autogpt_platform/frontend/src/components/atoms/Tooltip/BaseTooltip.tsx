"use client";

import * as React from "react";
import * as TooltipPrimitive from "@radix-ui/react-tooltip";

import { cn } from "@/lib/utils";

// A menu can move focus by script before the pointer ever focuses its trigger.
// In that case Chromium can still match :focus-visible after a mouse click.
export const TooltipPointerInputContext =
  React.createContext<React.RefObject<boolean> | null>(null);

function TooltipProvider(
  props: React.ComponentProps<typeof TooltipPrimitive.Provider>,
) {
  const parentInput = React.useContext(TooltipPointerInputContext);
  const pointerInput = React.useRef(false);

  React.useEffect(() => {
    if (parentInput) return;
    function onPointerDown() {
      pointerInput.current = true;
    }
    function onKeyDown() {
      pointerInput.current = false;
    }
    document.addEventListener("pointerdown", onPointerDown, true);
    document.addEventListener("keydown", onKeyDown, true);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown, true);
      document.removeEventListener("keydown", onKeyDown, true);
    };
  }, [parentInput]);

  return (
    <TooltipPointerInputContext.Provider value={parentInput ?? pointerInput}>
      <TooltipPrimitive.Provider disableHoverableContent {...props} />
    </TooltipPointerInputContext.Provider>
  );
}

interface Props {
  children: React.ReactNode;
  delayDuration?: number;
  /** Take the delay from the nearest TooltipProvider instead, as the deleted
   *  components/ui/tooltip did (700ms at the app root, 0 in the sidebar). */
  inheritDelay?: boolean;
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
  /** The app provider turns this on; pass `false` for a tooltip the pointer
   *  has to reach, such as one that scrolls. */
  disableHoverableContent?: boolean;
}

function Tooltip({
  children,
  delayDuration = 10,
  inheritDelay = false,
  open,
  onOpenChange,
  disableHoverableContent,
}: Props) {
  return (
    <TooltipPrimitive.Root
      delayDuration={inheritDelay ? undefined : delayDuration}
      open={open}
      onOpenChange={onOpenChange}
      disableHoverableContent={disableHoverableContent}
    >
      {children}
    </TooltipPrimitive.Root>
  );
}

// With `asChild` the child is the trigger element and keeps its own slot.
const TooltipTrigger = React.forwardRef<
  React.ElementRef<typeof TooltipPrimitive.Trigger>,
  React.ComponentPropsWithoutRef<typeof TooltipPrimitive.Trigger>
>((props, ref) => (
  <TooltipPrimitive.Trigger
    ref={ref}
    {...(props.asChild ? {} : { "data-slot": "tooltip-trigger" })}
    {...props}
  />
));
TooltipTrigger.displayName = TooltipPrimitive.Trigger.displayName;

// Opt-in: content renders inline by default, so a trigger inside an
// `overflow-hidden` ancestor clips its own tooltip. Wrap in this to escape.
const TooltipPortal = TooltipPrimitive.Portal;

// Shared with every tooltip in the app so they look the same: dark chip,
// light text.
export const tooltipContentClassName =
  // oxlint-disable-next-line design-system/no-misused-role -- the text is surface-muted (#F9F9FA); foreground-inverse is #FEFEFE, so the swap waits for a design call
  "z-overlay max-w-xs origin-(--radix-tooltip-content-transform-origin) overflow-hidden rounded-md bg-surface-inverse-hover px-3 py-1.5 text-caption font-normal leading-normal text-surface-muted animate-in fade-in-0 zoom-in-95 data-[state=closed]:animate-out data-[state=closed]:fade-out-0 data-[state=closed]:zoom-out-95 data-[side=bottom]:slide-in-from-top-2 data-[side=left]:slide-in-from-right-2 data-[side=right]:slide-in-from-left-2 data-[side=top]:slide-in-from-bottom-2";

// `card`: a light panel for a few lines about the thing hovered (a chat's
// full title and date), instead of the dark one-line hint.
const tooltipCardClassName =
  "z-overlay max-w-xs origin-(--radix-tooltip-content-transform-origin) overflow-hidden rounded-xl border border-border-base bg-surface px-3 py-2 text-body font-normal leading-5 text-foreground-base shadow-md animate-in fade-in-0 zoom-in-95 data-[state=closed]:animate-out data-[state=closed]:fade-out-0 data-[state=closed]:zoom-out-95 data-[side=bottom]:slide-in-from-top-2 data-[side=left]:slide-in-from-right-2 data-[side=right]:slide-in-from-left-2 data-[side=top]:slide-in-from-bottom-2";

const TooltipContent = React.forwardRef<
  React.ElementRef<typeof TooltipPrimitive.Content>,
  React.ComponentPropsWithoutRef<typeof TooltipPrimitive.Content> & {
    variant?: "card";
  }
>(({ className, sideOffset = 4, variant, ...props }, ref) => (
  <TooltipPrimitive.Content
    ref={ref}
    data-slot="tooltip-content"
    sideOffset={sideOffset}
    className={cn(
      variant === "card" ? tooltipCardClassName : tooltipContentClassName,
      // Important beats Radix's inline pointer style in dialogs; an explicit
      // override must likewise use !pointer-events-auto.
      "!pointer-events-none [[data-radix-popper-content-wrapper]:has(>&)]:pointer-events-none",
      className,
    )}
    {...props}
  />
));
TooltipContent.displayName = TooltipPrimitive.Content.displayName;

export {
  Tooltip,
  TooltipTrigger,
  TooltipContent,
  TooltipPortal,
  TooltipProvider,
};
