"use client";

import { Button } from "@/components/atoms/Button/Button";
import {
  type ButtonProps,
  extendedButtonVariants,
} from "@/components/atoms/Button/helpers";
import { Icon } from "@/components/atoms/Icon/Icon";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import { cn } from "@/lib/utils";
import { ArrowDown01Icon } from "@hugeicons/core-free-icons";
import React from "react";

export interface SplitButtonItem {
  key: string;
  label: React.ReactNode;
  onSelect: () => void;
}

interface Props {
  primaryLabel: React.ReactNode;
  onPrimaryClick: React.MouseEventHandler<HTMLButtonElement>;
  items?: SplitButtonItem[];
  /** Another menu in place of *items*, around the arrow it is given. */
  renderMenu?: (arrow: React.ReactElement) => React.ReactNode;
  variant?: ButtonProps["variant"];
  size?: ButtonProps["size"];
  leftIcon?: React.ReactNode;
  loading?: boolean;
  disabled?: boolean;
  /** Only the action is off; the menu still opens. */
  primaryDisabled?: boolean;
  primaryAriaLabel?: string;
  menuAriaLabel?: string;
  align?: "start" | "center" | "end";
  className?: string;
  buttonClassName?: string;
}

// A primary action segment (the Button atom) joined to a caret segment that
// opens a DropdownMenu of alternate actions, styled to read as one control.
// The caret is a raw button (styled with the shared Button variants) because
// Radix's asChild Slot needs a forwardRef child and the Button atom has none.
export function SplitButton({
  primaryLabel,
  onPrimaryClick,
  items = [],
  renderMenu,
  variant = "primary",
  size = "large",
  leftIcon,
  loading = false,
  disabled = false,
  primaryDisabled = false,
  primaryAriaLabel,
  menuAriaLabel = "More options",
  align = "end",
  className,
  buttonClassName,
}: Props) {
  const arrow = (
    <button
      type="button"
      disabled={disabled || loading}
      aria-label={menuAriaLabel}
      className={cn(
        extendedButtonVariants({ variant, size }),
        "min-w-0 rounded-l-none border-l border-l-border-strong px-2",
        buttonClassName,
      )}
    >
      <Icon icon={ArrowDown01Icon} size={14} />
    </button>
  );

  return (
    <div
      data-slot="split-button"
      className={cn("inline-flex items-stretch", className)}
    >
      <Button
        variant={variant}
        size={size}
        loading={loading}
        disabled={disabled || primaryDisabled}
        leftIcon={leftIcon}
        onClick={onPrimaryClick}
        aria-label={primaryAriaLabel}
        withTooltip={false}
        // oxlint-disable-next-line design-system/no-restyle -- a split button joins its halves: the primary gives up its right corners and border to the menu trigger
        className={cn("min-w-0 rounded-r-none border-r-0", buttonClassName)}
      >
        {primaryLabel}
      </Button>
      {renderMenu ? (
        renderMenu(arrow)
      ) : (
        <DropdownMenu>
          <DropdownMenuTrigger asChild>{arrow}</DropdownMenuTrigger>
          <DropdownMenuContent align={align}>
            {items.map((item) => (
              <DropdownMenuItem
                key={item.key}
                onSelect={item.onSelect}
                data-testid={`split-button-item-${item.key}`}
              >
                {item.label}
              </DropdownMenuItem>
            ))}
          </DropdownMenuContent>
        </DropdownMenu>
      )}
    </div>
  );
}
