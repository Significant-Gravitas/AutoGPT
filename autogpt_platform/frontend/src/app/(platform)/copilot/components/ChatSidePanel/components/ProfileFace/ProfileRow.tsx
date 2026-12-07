"use client";

import { ArrowRight01Icon } from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import { Icon } from "@/components/atoms/Icon/Icon";
import { OverflowText } from "@/components/atoms/OverflowText/OverflowText";

interface Props {
  icon: IconSvgElement;
  title: string;
  detail?: string | null;
  /** Opens the row's own view in the panel; without it the row is static. */
  onSelect?: () => void;
}

/** One schedule, workflow or skill: an icon tile, its name and a line about
 *  it. */
export function ProfileRow({ icon, title, detail, onSelect }: Props) {
  const content = (
    <>
      <span className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-surface-hover">
        <Icon icon={icon} size={16} tone="secondary" />
      </span>
      <span className="flex min-w-0 flex-1 flex-col">
        <OverflowText
          value={title}
          variant="body"
          tone="primary"
          overflow="fade"
        />
        {detail && (
          <OverflowText
            value={detail}
            variant="body"
            tone="muted"
            overflow="fade"
          />
        )}
      </span>
    </>
  );

  if (!onSelect) {
    return (
      <div className="flex w-full min-w-0 items-center gap-3 rounded-lg px-2.5 py-2">
        {content}
      </div>
    );
  }

  return (
    <button
      type="button"
      onClick={onSelect}
      className="flex w-full min-w-0 items-center gap-3 rounded-lg px-2.5 py-2 text-left transition-colors duration-fast ease-out hover:bg-surface-hover/70 focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none"
    >
      {content}
      <Icon icon={ArrowRight01Icon} size={16} tone="muted" />
    </button>
  );
}
