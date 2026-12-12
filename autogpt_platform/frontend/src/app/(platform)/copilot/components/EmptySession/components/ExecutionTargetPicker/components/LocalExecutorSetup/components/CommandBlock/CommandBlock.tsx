"use client";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { cn } from "@/lib/utils";
import { Copy01Icon, Tick02Icon } from "@hugeicons/core-free-icons";
import { useCommandBlock } from "./useCommandBlock";

const COPY_COMMAND = "Copy command";
const SAID_OF_THE_COPY = {
  idle: "",
  copied: "Command copied.",
  failed: "Could not copy the command. Select it and copy it by hand.",
};

interface Props {
  command: string;
  className?: string;
}

export function CommandBlock({ command, className }: Props) {
  const { copyState, copy } = useCommandBlock(command);
  const isCopied = copyState === "copied";

  return (
    <div className={className}>
      <div className="flex items-center gap-2 rounded-xl bg-surface-inverse-hover py-2 pr-2 pl-4">
        <pre className="scrollbar-thin min-w-0 flex-1 scrollbar-thumb-fill-medium scrollbar-track-transparent overflow-x-auto text-left font-mono text-body-sm text-foreground-inverse">
          <code translate="no">{command}</code>
        </pre>
        <Tooltip>
          <TooltipTrigger asChild>
            {/* The Button atom's focus ring is the near-black one, which
                does not show on this dark box. */}
            <button
              type="button"
              aria-label={COPY_COMMAND}
              onClick={copy}
              className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-surface/10 text-foreground-inverse transition-colors hover:bg-surface/20 focus-visible:ring-2 focus-visible:ring-foreground-inverse focus-visible:outline-none"
            >
              <Icon
                icon={isCopied ? Tick02Icon : Copy01Icon}
                size={16}
                tone={isCopied ? "success-light" : undefined}
                aria-hidden="true"
              />
            </button>
          </TooltipTrigger>
          <TooltipContent>{COPY_COMMAND}</TooltipContent>
        </Tooltip>
      </div>
      {/* Always there, so a screen reader hears the words arrive. The tick
          already shows a copy; only a failure needs to be seen here too. */}
      <Text
        variant="small"
        tone="error"
        role="status"
        className={cn(copyState === "failed" ? "mt-1" : "sr-only")}
      >
        {SAID_OF_THE_COPY[copyState]}
      </Text>
    </div>
  );
}
