import { ArrowRight01Icon } from "@hugeicons/core-free-icons";
import type { ReactNode } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

export const ROW_CLASS =
  "flex w-full items-center gap-3 px-4 py-3 text-left transition-colors duration-fast hover:bg-surface-hover focus-visible:bg-surface-hover focus-visible:outline-none";

export function RowList({ children }: { children: ReactNode }) {
  return (
    <ul className="flex flex-col divide-y divide-separator overflow-hidden rounded-lg border border-separator bg-surface">
      {children}
    </ul>
  );
}

export function RowArrow() {
  return (
    <Icon
      icon={ArrowRight01Icon}
      size={16}
      tone="muted"
      className="shrink-0"
    />
  );
}

interface LoadFailedProps {
  message: string;
  onRetry: () => void;
}

/** A list in a box that couldn't be read. */
export function LoadFailed({ message, onRetry }: LoadFailedProps) {
  return (
    <div
      role="alert"
      className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-separator bg-surface px-4 py-3"
    >
      <Text variant="body" tone="secondary">
        {message}
      </Text>
      <Button variant="secondary" size="row" onClick={onRetry}>
        Try again
      </Button>
    </div>
  );
}
