"use client";

import { WorkButton } from "@/app/(platform)/components/PlanLine/WorkButton";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  scopeExpertID: string | null;
  scopeName: string;
  offReason: string | null;
  onViewSummary: () => void;
}

export function SummaryCard({
  scopeExpertID,
  scopeName,
  offReason,
  onViewSummary,
}: Props) {
  const isAutoPilot = scopeExpertID === null;
  return (
    <div className="flex flex-col gap-3 rounded-large border border-border-base bg-surface px-4 py-4 shadow-message-table sm:flex-row sm:items-center sm:justify-between">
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
      <WorkButton
        offReason={offReason}
        variant="primary"
        size="small"
        onClick={onViewSummary}
      >
        {isAutoPilot ? "View my summary" : `View ${scopeName}'s summary`}
      </WorkButton>
    </div>
  );
}
