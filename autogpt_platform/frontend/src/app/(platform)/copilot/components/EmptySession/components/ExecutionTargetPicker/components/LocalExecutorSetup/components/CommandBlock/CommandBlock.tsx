"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { Copy01Icon, Tick02Icon } from "@hugeicons/core-free-icons";
import { useCommandBlock } from "./useCommandBlock";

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
      <div className="flex items-center gap-2">
        <pre className="min-w-0 flex-1 overflow-x-auto rounded-lg bg-surface-inverse-hover px-3 py-2 text-left font-mono text-caption text-foreground-inverse">
          <code translate="no">{command}</code>
        </pre>
        <Button
          type="button"
          variant="secondary"
          size="small"
          leadingIcon={isCopied ? Tick02Icon : Copy01Icon}
          onClick={copy}
          className="shrink-0"
        >
          {isCopied ? "Copied" : "Copy"}
        </Button>
      </div>
      {/* Always there, so a screen reader hears the words arrive. The button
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
