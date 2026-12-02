"use client";

import { Text } from "@/components/atoms/Text/Text";
import { HIDDEN_FROM_REPLAY } from "@/lib/replay-privacy";
import { cn } from "@/lib/utils";
import type { ReactNode } from "react";
import { StickyFooter } from "../../StickyFooter";

interface Props {
  title: string;
  // A step up from the live panel's title, for the question that ends the
  // interview.
  isTitleProminent?: boolean;
  children: ReactNode;
  // Under the rows, held at the bottom of the window while the panel runs
  // past it.
  footer?: ReactNode;
}

// The panel beside the typed chat, kept out of session replay. It grows with
// its rows.
export function PanelFrame({
  title,
  isTitleProminent = false,
  children,
  footer,
}: Props) {
  return (
    <section
      aria-label="Your profile"
      className={cn(
        HIDDEN_FROM_REPLAY,
        "flex w-full flex-col gap-3 rounded-xl border border-border-base bg-surface p-5",
      )}
    >
      <Text
        variant={isTitleProminent ? "body" : "small"}
        weight="medium"
        tone="muted"
        className="shrink-0"
      >
        {title}
      </Text>
      {/* Reaches into the padding so a changed row's bar and a button's
          focus ring are not cut off. */}
      <dl
        data-testid="profile-panel-rows"
        className="-mx-3 -mb-1 flex flex-col gap-3 px-3 pb-1"
      >
        {children}
      </dl>
      {footer && <StickyFooter corner="xl">{footer}</StickyFooter>}
    </section>
  );
}
