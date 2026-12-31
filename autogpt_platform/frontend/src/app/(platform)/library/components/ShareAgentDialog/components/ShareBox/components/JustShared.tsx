"use client";

import { Link01Icon, Tick02Icon } from "@hugeicons/core-free-icons";
import { useRef, useState } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useMountEffect } from "@/hooks/useMountEffect";

interface Props {
  teamName: string;
  canRun: boolean;
  /** Where the team opens it, as a path. */
  href: string;
  isDisabled: boolean;
  onUndo: () => void;
}

export function JustShared({
  teamName,
  canRun,
  href,
  isDisabled,
  onUndo,
}: Props) {
  const { toast } = useToast();
  const [isCopied, setIsCopied] = useState(false);
  const box = useRef<HTMLDivElement>(null);

  useMountEffect(() => {
    box.current?.scrollIntoView({ block: "nearest" });
  });

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(`${window.location.origin}${href}`);
      setIsCopied(true);
    } catch {
      toast({ title: "Couldn't copy link", variant: "destructive" });
    }
  }

  return (
    <div
      ref={box}
      className="flex flex-col gap-2.5 rounded-xl bg-surface-muted p-3"
    >
      <div className="flex items-start gap-2" role="status">
        <Icon
          icon={Tick02Icon}
          size={16}
          tone="success"
          className="mt-0.5 shrink-0"
        />
        <Text variant="small" tone="secondary" className="min-w-0 break-words">
          {teamName} can {canRun ? "run" : "view"} it now. Nobody has been told.
        </Text>
      </div>
      <div className="flex items-center gap-2 pl-6">
        <Button
          variant="secondary"
          size="row"
          leadingIcon={isCopied ? Tick02Icon : Link01Icon}
          onClick={handleCopy}
        >
          {isCopied ? "Link copied" : "Copy a link for them"}
        </Button>
        <Button
          variant="ghost"
          size="row"
          disabled={isDisabled}
          onClick={onUndo}
        >
          Undo
        </Button>
      </div>
    </div>
  );
}
