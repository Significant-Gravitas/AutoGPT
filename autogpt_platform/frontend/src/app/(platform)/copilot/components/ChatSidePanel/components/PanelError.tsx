"use client";

import { RefreshIcon } from "@hugeicons/core-free-icons";
import { useState } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

interface Props {
  message: string;
  /** Asks again; a promise keeps the button busy until it settles. */
  onRetry: () => unknown;
  /** `inline` for a row inside a card, `block` for a view's whole body. */
  layout?: "inline" | "block";
}

/** What the side panel shows when a read failed: what did not load and a
 *  way to ask again. */
export function PanelError({ message, onRetry, layout = "block" }: Props) {
  const [isRetrying, setIsRetrying] = useState(false);

  async function handleRetry() {
    setIsRetrying(true);
    try {
      await onRetry();
    } finally {
      setIsRetrying(false);
    }
  }

  return (
    <div
      role="alert"
      className={cn(
        "flex items-center",
        layout === "block"
          ? "flex-col gap-3 px-1 py-6 text-center"
          : "justify-between gap-3 px-2.5 py-1.5",
      )}
    >
      <Text variant="body" tone="muted" className="min-w-0">
        {message}
      </Text>
      <Button
        variant="outline"
        size="xs"
        leadingIcon={RefreshIcon}
        loading={isRetrying}
        onClick={handleRetry}
        className="shrink-0"
      >
        Try again
      </Button>
    </div>
  );
}
