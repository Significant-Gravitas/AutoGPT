"use client";

import { useContext, type ReactElement } from "react";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
  TooltipPointerInputContext,
} from "@/components/atoms/Tooltip/BaseTooltip";

interface Props {
  children: ReactElement;
  label: string;
}

export function IconButtonTooltip({ children, label }: Props) {
  const pointerInput = useContext(TooltipPointerInputContext);

  return (
    <Tooltip>
      <TooltipTrigger
        asChild
        onFocus={(event) => {
          // A menu or dialog hands focus back after a click too. The button's
          // own focus handler has already run; this only skips Radix's open.
          if (pointerInput?.current) event.preventDefault();
        }}
      >
        {children}
      </TooltipTrigger>
      <TooltipContent data-slot="button-tooltip">{label}</TooltipContent>
    </Tooltip>
  );
}
