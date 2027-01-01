import type { ReactNode } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

interface Props {
  /** What couldn't be loaded. */
  children: ReactNode;
  isRetrying?: boolean;
  onRetry: () => void;
  className?: string;
}

export function LoadFailure({
  children,
  isRetrying,
  onRetry,
  className,
}: Props) {
  return (
    <div role="alert" className={cn("flex items-center gap-3", className)}>
      <Text variant="body" tone="muted">
        {children}
      </Text>
      <Button
        variant="secondary"
        size="small"
        loading={isRetrying}
        onClick={onRetry}
      >
        Try again
      </Button>
    </div>
  );
}
