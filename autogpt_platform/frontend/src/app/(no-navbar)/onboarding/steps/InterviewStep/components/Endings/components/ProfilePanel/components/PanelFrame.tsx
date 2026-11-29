"use client";

import { Text } from "@/components/atoms/Text/Text";
import { HIDDEN_FROM_REPLAY } from "@/lib/replay-privacy";
import { cn } from "@/lib/utils";
import type { ReactNode } from "react";

interface Props {
  title: string;
  children: ReactNode;
}

// The panel beside the typed chat, kept out of session replay.
export function PanelFrame({ title, children }: Props) {
  return (
    <section
      aria-label="Your profile"
      className={cn(
        HIDDEN_FROM_REPLAY,
        "flex w-full flex-col gap-3 rounded-xl border border-border-base bg-surface p-5",
      )}
    >
      <Text variant="small" weight="medium" tone="muted">
        {title}
      </Text>
      <dl className="flex flex-col gap-3">{children}</dl>
    </section>
  );
}
