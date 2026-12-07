"use client";

import { ArrowLeft02Icon } from "@hugeicons/core-free-icons";
import { Button } from "@/components/atoms/Button/Button";
import { OverflowText } from "@/components/atoms/OverflowText/OverflowText";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  title: string;
  /** How many the list holds, or e.g. "3 of 17" while it is filtered. */
  count?: number | string;
  onBack: () => void;
}

/** The one header every pushed view has: back, the view's name and, for a
 *  list, how many it holds. */
export function PanelViewHeader({ title, count, onBack }: Props) {
  return (
    // The right end stays clear for the panel's own corner buttons.
    <div className="flex h-7 min-w-0 items-center gap-1.5 pr-16">
      <Button
        variant="ghost"
        size="icon-bar"
        shape="soft"
        leadingIcon={ArrowLeft02Icon}
        onClick={onBack}
        aria-label="Back"
        className="shrink-0"
      />
      <h2 className="min-w-0">
        <OverflowText
          value={title}
          variant="large"
          tone="primary"
          overflow="fade"
        />
      </h2>
      {count !== undefined && (
        <Text as="span" variant="body" tone="muted" tabular>
          {count}
        </Text>
      )}
    </div>
  );
}
