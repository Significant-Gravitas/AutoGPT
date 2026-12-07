"use client";

import type { ReactNode } from "react";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  title: string;
  count?: number;
  action?: ReactNode;
  /** Drop the card so the content sits on the panel, like the Files page. */
  plain?: boolean;
  children: ReactNode;
}

/**
 * A titled card in the chat's side panel: a quiet label outside, the rows in
 * a card on the panel. Keeping the title out of the card is what separates
 * one section from the next.
 */
export function StackSection({
  title,
  count,
  action,
  plain = false,
  children,
}: Props) {
  return (
    <section className="flex min-w-0 flex-col">
      <div className="mb-2 flex h-5 items-center gap-1.5 px-4">
        <Text tone="muted" variant="body">
          {title}
          {count === undefined ? "" : ` (${count})`}
        </Text>
        {action && <div className="ml-auto flex items-center">{action}</div>}
      </div>
      {plain ? (
        <div>{children}</div>
      ) : (
        <div className="overflow-hidden rounded-2xl border border-border-base bg-surface p-1.5">
          {children}
        </div>
      )}
    </section>
  );
}
