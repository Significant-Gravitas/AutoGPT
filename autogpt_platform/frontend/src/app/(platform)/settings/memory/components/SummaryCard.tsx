"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  scopeExpertID: string | null;
  scopeName: string;
  onViewSummary: () => void;
}

export function SummaryCard({
  scopeExpertID,
  scopeName,
  onViewSummary,
}: Props) {
  const isAutoPilot = scopeExpertID === null;
  return (
    <div className="flex flex-col gap-3 rounded-large border border-border-base bg-surface px-4 py-4 shadow-message-table @xl:flex-row @xl:items-center @xl:justify-between">
      <div className="flex min-w-0 flex-col">
        <Text variant="body" weight="medium" as="span">
          Memory summary
        </Text>
        <Text variant="small" as="span" tone="muted">
          {isAutoPilot
            ? "Ask Otto what it knows about you. Opens a chat — you can correct or forget anything from there."
            : `Ask ${scopeName} what they know about you and their work. Opens a chat.`}
        </Text>
      </div>
      <Button
        variant="primary"
        size="small"
        className="shrink-0"
        onClick={onViewSummary}
      >
        {isAutoPilot ? "View my summary" : `View ${scopeName}'s summary`}
      </Button>
    </div>
  );
}
