"use client";

import { Button } from "@/components/atoms/Button/Button";
import {
  type ButtonProps,
  extendedButtonVariants,
} from "@/components/atoms/Button/helpers";
import { Icon } from "@/components/atoms/Icon/Icon";
import { cn } from "@/lib/utils";
import { ArrowDown01Icon } from "@hugeicons/core-free-icons";
import React from "react";

interface Props {
  primaryLabel: React.ReactNode;
  /** Left out where the button submits its form. */
  onPrimaryClick?: React.MouseEventHandler<HTMLButtonElement>;
  type?: "button" | "submit";
  /** The menu the caret opens, around the caret: call `caret` with the props
   *  its trigger needs. */
  renderMenu: (
    caret: (
      props: React.ComponentPropsWithoutRef<"button">,
    ) => React.ReactElement,
  ) => React.ReactNode;
  variant?: ButtonProps["variant"];
  size?: ButtonProps["size"];
  leftIcon?: React.ReactNode;
  loading?: boolean;
  disabled?: boolean;
  /** Only the action is off; the menu still opens. */
  primaryDisabled?: boolean;
  primaryAriaLabel?: string;
  menuAriaLabel?: string;
  className?: string;
  buttonClassName?: string;
  "data-id"?: string;
  "data-testid"?: string;
}

// A primary action segment (the Button atom) joined to a caret segment that
// opens a menu of alternatives, styled to read as one control. The caret is a
// raw button (styled with the shared Button variants) because Radix's asChild
// Slot needs a forwardRef child and the Button atom has none.
export function SplitButton({
  primaryLabel,
  onPrimaryClick,
  type = "button",
  renderMenu,
  variant = "primary",
  size = "large",
  leftIcon,
  loading = false,
  disabled = false,
  primaryDisabled = false,
  primaryAriaLabel,
  menuAriaLabel = "More options",
  className,
  buttonClassName,
  "data-id": dataId,
  "data-testid": testId,
}: Props) {
  return (
    <div
      data-slot="split-button"
      className={cn("inline-flex items-stretch *:first:grow", className)}
    >
      <Button
        variant={variant}
        size={size}
        loading={loading}
        disabled={disabled || primaryDisabled}
        leftIcon={leftIcon}
        type={type}
        onClick={onPrimaryClick}
        data-id={dataId}
        data-testid={testId}
        aria-label={primaryAriaLabel}
        withTooltip={false}
        // oxlint-disable-next-line design-system/no-restyle -- a split button joins its halves: the primary gives up its right corners and border to the menu trigger
        className={cn("min-w-0 rounded-r-none border-r-0", buttonClassName)}
      >
        {primaryLabel}
      </Button>
      {renderMenu((props) => (
        <button
          type="button"
          disabled={disabled || loading}
          aria-label={menuAriaLabel}
          {...props}
          className={cn(
            extendedButtonVariants({ variant, size }),
            "rounded-l-none border-l border-l-border-strong",
            buttonClassName,
            // The caret's own size, whatever the caller gives the label.
            "min-w-0 px-2",
          )}
        >
          <Icon icon={ArrowDown01Icon} size={14} />
        </button>
      ))}
    </div>
  );
}
