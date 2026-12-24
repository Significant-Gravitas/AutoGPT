"use client";

import { useEffect, useState } from "react";
import { isMacPlatform } from "@/lib/platform";
import { cn } from "@/lib/utils";

interface Props {
  letter: string;
  className?: string;
}

export function ShortcutHint({ letter, className }: Props) {
  const [isMac, setIsMac] = useState(true);
  useEffect(() => setIsMac(isMacPlatform()), []);

  const keys = [isMac ? "⌘" : "Ctrl", "⇧", letter];

  return (
    <span
      aria-hidden
      className={cn(
        "ml-auto hidden items-center gap-0.5 group-hover/menu-item:flex group-data-[collapsible=icon]:!hidden",
        className,
      )}
    >
      {keys.map((key) => (
        <kbd
          key={key}
          className="rounded border border-border-strong bg-surface-muted px-1.5 py-1 font-sans text-caption-sm leading-none text-foreground-body"
        >
          {key}
        </kbd>
      ))}
    </span>
  );
}
