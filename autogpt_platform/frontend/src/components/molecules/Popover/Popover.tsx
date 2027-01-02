"use client";

import * as PopoverPrimitive from "@radix-ui/react-popover";
import * as React from "react";

import { ReachMessages } from "@/components/molecules/Toast/components/MessageLayer/ReachMessages";
import { cn } from "@/lib/utils";

const ModalContext = React.createContext(false);

function Popover({
  modal = false,
  ...props
}: React.ComponentProps<typeof PopoverPrimitive.Root>) {
  return (
    <ModalContext.Provider value={modal}>
      <PopoverPrimitive.Root modal={modal} {...props} />
    </ModalContext.Provider>
  );
}

const PopoverTrigger = React.forwardRef<
  React.ElementRef<typeof PopoverPrimitive.Trigger>,
  React.ComponentPropsWithoutRef<typeof PopoverPrimitive.Trigger>
>((props, ref) => (
  <PopoverPrimitive.Trigger ref={ref} data-slot="popover-trigger" {...props} />
));
PopoverTrigger.displayName = PopoverPrimitive.Trigger.displayName;

const PopoverAnchor = React.forwardRef<
  React.ElementRef<typeof PopoverPrimitive.Anchor>,
  React.ComponentPropsWithoutRef<typeof PopoverPrimitive.Anchor>
>((props, ref) => (
  <PopoverPrimitive.Anchor ref={ref} data-slot="popover-anchor" {...props} />
));
PopoverAnchor.displayName = PopoverPrimitive.Anchor.displayName;

const PopoverClose = PopoverPrimitive.Close;

// `menu`: a rounder, higher panel whose rows run to its edges (the account
// menu and its submenus).
const VARIANTS = {
  menu: "rounded-2xl p-0 shadow-lg",
} as const;

const PopoverContent = React.forwardRef<
  React.ElementRef<typeof PopoverPrimitive.Content>,
  React.ComponentPropsWithoutRef<typeof PopoverPrimitive.Content> & {
    variant?: keyof typeof VARIANTS;
  }
>(
  (
    {
      className,
      align = "center",
      sideOffset = 4,
      variant,
      children,
      ...props
    },
    ref,
  ) => {
    const isModal = React.useContext(ModalContext);
    return (
      <PopoverPrimitive.Portal>
        <PopoverPrimitive.Content
          ref={ref}
          align={align}
          sideOffset={sideOffset}
          data-slot="popover-popup"
          className={cn(
            "z-overlay w-72 rounded-lg border border-border-base bg-surface p-4 text-foreground-strong shadow-md outline-none data-[side=bottom]:slide-in-from-top-2 data-[side=left]:slide-in-from-right-2 data-[side=right]:slide-in-from-left-2 data-[side=top]:slide-in-from-bottom-2 data-[state=closed]:animate-out data-[state=closed]:fade-out-0 data-[state=closed]:zoom-out-95 data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=open]:zoom-in-95",
            variant && VARIANTS[variant],
            className,
          )}
          {...props}
        >
          {children}
          {/* Only where it keeps the focus: any other one would speak for the
          dialog around it, and take the messages from that when it closes. */}
          {isModal && <ReachMessages />}
        </PopoverPrimitive.Content>
      </PopoverPrimitive.Portal>
    );
  },
);
PopoverContent.displayName = PopoverPrimitive.Content.displayName;

export { Popover, PopoverAnchor, PopoverClose, PopoverContent, PopoverTrigger };
