"use client";

import { Text } from "@/components/atoms/Text/Text";
import { HIDDEN_FROM_REPLAY } from "@/lib/replay-privacy";
import { cn } from "@/lib/utils";
import type { ReactNode } from "react";

interface Props {
  title: string;
  children: ReactNode;
  // Under the rows, always in view: only the rows scroll.
  footer?: ReactNode;
}

// The panel beside the typed chat, kept out of session replay.
export function PanelFrame({ title, children, footer }: Props) {
  return (
    <section
      aria-label="Your profile"
      className={cn(
        HIDDEN_FROM_REPLAY,
        "flex min-h-0 w-full flex-col gap-3 rounded-xl border border-border-base bg-surface p-5",
      )}
    >
      <Text variant="small" weight="medium" tone="muted" className="shrink-0">
        {title}
      </Text>
      {/* Reaches into the padding so a changed row's bar and a button's
          focus ring are not cut off where the rows scroll. Its scroll bar is
          drawn by the page, so it shows whenever the rows do not fit, also
          where the system hides scroll bars until something scrolls. */}
      <dl
        data-testid="profile-panel-rows"
        className="-mx-3 -mb-1 flex min-h-0 flex-col gap-3 overflow-y-auto px-3 pb-1 [&::-webkit-scrollbar]:w-1.5 [&::-webkit-scrollbar-thumb]:rounded-full [&::-webkit-scrollbar-thumb]:bg-border-base [&::-webkit-scrollbar-track]:bg-transparent"
      >
        {children}
      </dl>
      {footer && <div className="shrink-0">{footer}</div>}
    </section>
  );
}
