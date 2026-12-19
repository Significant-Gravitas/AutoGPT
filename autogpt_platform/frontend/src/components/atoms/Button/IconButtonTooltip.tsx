"use client";

import { useContext, useRef, useState, type ReactElement } from "react";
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
  const [open, setOpen] = useState(false);
  const pointerInput = useContext(TooltipPointerInputContext);
  const allowOpen = useRef(true);

  return (
    <Tooltip
      open={open}
      onOpenChange={(next) => {
        if (!next || allowOpen.current) setOpen(next);
      }}
    >
      <TooltipTrigger
        asChild
        onFocus={() => {
          // Menus and dialogs restore focus after pointer and keyboard input.
          // Let their focus handlers run in either case.
          allowOpen.current = !pointerInput?.current;
        }}
        onPointerMove={() => {
          allowOpen.current = true;
        }}
      >
        {children}
      </TooltipTrigger>
      <TooltipContent data-slot="button-tooltip">{label}</TooltipContent>
    </Tooltip>
  );
}
