"use client";

import { ArrowUpRight01Icon, Cancel01Icon } from "@hugeicons/core-free-icons";
import { Button } from "@/components/atoms/Button/Button";

interface Props {
  /** The full page of what the panel shows, when it has one. */
  fullPageHref?: string;
  closeLabel: string;
  onClose: () => void;
}

/** The panel's own buttons while a view without the tab row shows (the
 *  profile, or a run opened from Activity): in the scrolling content, over
 *  the top corner, so they leave with what scrolls instead of covering it.
 *  Each view's header keeps its right end clear for them. */
export function PanelCornerActions({
  fullPageHref,
  closeLabel,
  onClose,
}: Props) {
  return (
    <div className="absolute top-2 right-2 z-raised flex items-center gap-0.5">
      {fullPageHref && (
        <Button
          as="NextLink"
          href={fullPageHref}
          variant="ghost"
          size="icon-bar"
          shape="soft"
          leadingIcon={ArrowUpRight01Icon}
          aria-label="Open full profile"
        />
      )}
      <Button
        variant="ghost"
        size="icon-bar"
        shape="soft"
        leadingIcon={Cancel01Icon}
        onClick={onClose}
        aria-label={closeLabel}
      />
    </div>
  );
}
