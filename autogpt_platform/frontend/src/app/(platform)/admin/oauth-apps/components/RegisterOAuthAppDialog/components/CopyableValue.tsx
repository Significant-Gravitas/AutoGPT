"use client";

import { Copy01Icon } from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { toast } from "@/components/molecules/Toast/use-toast";
import { cn } from "@/lib/utils";

interface Props {
  label: string;
  value: string;
  secret?: boolean;
}

export function CopyableValue({ label, value, secret = false }: Props) {
  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(value);
      toast({ title: `${label} copied`, variant: "success" });
    } catch {
      toast({
        title: "Couldn't copy to the clipboard",
        description: `Select the ${label.toLowerCase()} and copy it by hand.`,
        variant: "destructive",
      });
    }
  }

  return (
    <div className="flex flex-col gap-1">
      <Text variant="small" weight="medium" tone="secondary">
        {label}
      </Text>
      <div className="flex items-center gap-2 rounded-md border border-border-base bg-surface-muted p-3">
        {/* ph-no-capture keeps a one-time secret out of PostHog session replays. */}
        <code
          className={cn(
            "flex-1 font-mono text-caption break-all text-foreground-emphasis",
            secret && "ph-no-capture",
          )}
        >
          {value}
        </code>
        <Button
          variant="secondary"
          size="small"
          leadingIcon={Copy01Icon}
          aria-label={`Copy ${label.toLowerCase()}`}
          onClick={handleCopy}
        >
          Copy
        </Button>
      </div>
    </div>
  );
}
