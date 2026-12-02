"use client";

import { cn } from "@/lib/utils";
import type { ReactNode } from "react";

interface Props {
  children: ReactNode;
  // The card's own corner, which the footer's bottom corners follow.
  corner: "xl" | "large";
}

// The last part of a profile card, held at the bottom of the window while
// the card runs past it, so its button is always in reach. It reaches over
// the card's padding so the rows pass behind it.
export function StickyFooter({ children, corner }: Props) {
  return (
    <div
      data-testid="profile-card-footer"
      className={cn(
        "sticky bottom-0 z-raised -mx-5 -mb-5 shrink-0 bg-surface px-5 pt-3 pb-5",
        corner === "xl" ? "rounded-b-xl" : "rounded-b-large",
      )}
    >
      {children}
    </div>
  );
}
