import { useEffect, useRef } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  isSending: boolean;
  onDecline: () => void;
  onKeep: () => void;
}

/** Asks once more: a declined invitation can't be taken back up. */
export function DeclineConfirm({ isSending, onDecline, onKeep }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    ref.current?.focus();
  }, []);

  return (
    <div
      ref={ref}
      role="group"
      aria-label="Decline this invitation? To join later you would need a new one."
      tabIndex={-1}
      className="flex flex-col gap-3 rounded-lg bg-surface-muted p-4 outline-none"
    >
      <Text variant="body">
        Decline this invitation? To join later you would need a new one.
      </Text>
      <div className="flex flex-wrap items-center gap-2">
        <Button
          variant="secondary"
          size="small"
          loading={isSending}
          onClick={onDecline}
        >
          Decline
        </Button>
        <Button
          variant="ghost"
          size="small"
          tone="secondary"
          disabled={isSending}
          onClick={onKeep}
        >
          Keep it
        </Button>
      </div>
    </div>
  );
}
