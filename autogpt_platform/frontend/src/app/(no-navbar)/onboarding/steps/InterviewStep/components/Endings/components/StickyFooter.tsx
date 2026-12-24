"use client";

import type { ReactNode } from "react";

interface Props {
  children: ReactNode;
}

// The last part of a profile card, held at the bottom of the window while
// the card runs past it, so its button is always in reach. It reaches over
// the card's padding so the rows pass behind it.
export function StickyFooter({ children }: Props) {
  return (
    <div
      data-testid="profile-card-footer"
      className="sticky bottom-0 z-raised -mx-5 -mb-5 shrink-0 rounded-b-xl bg-surface px-5 pt-3 pb-5"
    >
      {children}
    </div>
  );
}
